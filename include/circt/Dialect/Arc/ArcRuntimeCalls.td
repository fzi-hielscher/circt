//===- ArcRuntimeCalls.td - Arc runtime library calls ------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Operations mapping one-to-one to the `arcRuntimeIR_*` functions of the
// ArcRuntime library. Besides the ops themselves, circt-tblgen generates the
// LLVM function declarations and call lowerings
// (`-gen-arc-runtime-call-lowering`), the documented prototypes of the runtime
// functions (`-gen-arc-runtime-ir-interface`), and the runtime's
// `APICallbacks` struct used for binding the functions to the JIT
// (`-gen-arc-runtime-api-callbacks`) from these definitions. The description
// of each operation documents the contract of its runtime function.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_ARCRUNTIMECALLS_TD
#define CIRCT_DIALECT_ARC_ARCRUNTIMECALLS_TD

include "circt/Dialect/Arc/ArcRuntimeCallBase.td"

//===----------------------------------------------------------------------===//
// Runtime Calls
//===----------------------------------------------------------------------===//

def RuntimeCallAllocInstanceOp : ArcRuntimeCallOp<"alloc_instance"> {
  let description = [{
    Allocate and initialize the state for a new instance of the given hardware
    model.

    This function must allocate an `ArcState` struct with at least
    `model->numStateBytes` bytes provided for the `modelState` array.
    It must return the pointer to the zero initialized model state which is
    required to be 16-byte-aligned.

    `args` is a zero terminated string containing implementation specific
    options for the new instance or `null`.
  }];
  let arguments = (ins
    ArcRuntimeArg<ArcRuntimePtr, "const ArcRuntimeModelInfo *">:$model,
    ArcRuntimeArg<ArcRuntimePtr, "const char *">:$args
  );
  let results = (outs ArcRuntimeRes<ArcRuntimeContext, "uint8_t *", [
    ArcRuntimeNoAlias, ArcRuntimeNoUndef, ArcRuntimeNonNull,
    ArcRuntimeAlign<16>
  ]>:$modelState);
}

def RuntimeCallDeleteInstanceOp : ArcRuntimeCallOp<"delete_instance"> {
  let description = [{
    Destroy and deallocate the state of a model instance.

    This function is responsible for releasing all resources that previously
    have been allocated by `arcRuntimeIR_allocInstance`.
  }];
  // Deallocates the state, so the model state attributes do not apply.
  let arguments = (ins
    ArcRuntimeArg<ArcRuntimeContext, "uint8_t *">:$modelState
  );
}

class ArcRuntimeLifecycleCallOp<string name, string desc>
  : ArcRuntimeCallOp<name> {
  let description = desc;
  let arguments = (ins ArcRuntimeModelState<>:$modelState);
  let results = (outs ArcRuntimeRes<ArcRuntimeI64, "uint64_t">:$status);
}

def RuntimeCallInitializeOp : ArcRuntimeLifecycleCallOp<"initialize", [{
  Run the model's initial procedures. See `arcRuntimeInitialize`.
}]>;
def RuntimeCallEvalOp : ArcRuntimeLifecycleCallOp<"eval", [{
  Evaluate one step of the model. See `arcRuntimeEval`.
}]>;
def RuntimeCallRunOp : ArcRuntimeLifecycleCallOp<"run", [{
  Run the model until it terminates or goes quiescent. See `arcRuntimeRun`.
}]>;
def RuntimeCallFinalizeOp : ArcRuntimeLifecycleCallOp<"finalize", [{
  Run the model's final procedures. See `arcRuntimeFinalize`.
}]>;

def RuntimeCallFormatOp : ArcRuntimeCallOp<"format"> {
  let description = [{
    Prints a formatted string to stdout.

    `fmt` is an array of `FmtDescriptor` objects, ending in a descriptor with
    action `Action_End`.

    The values to format are passed as variadic arguments.
  }];
  let arguments = (ins
    ArcRuntimeArg<ArcRuntimePtr,
                  "const ::circt::arc::runtime::FmtDescriptor *">:$fmt,
    Variadic<AnyType>:$values
  );
}

def RuntimeCallFormatToStreamOp : ArcRuntimeCallOp<"format_to_stream"> {
  let description = [{
    Prints a formatted string to the given stream.

    `fmt` is an array of `FmtDescriptor` objects, ending in a descriptor with
    action `Action_End`.

    The values to format are passed as variadic arguments.
  }];
  let arguments = (ins
    ArcRuntimeArg<ArcRuntimePtr, "uint8_t *">:$stream,
    ArcRuntimeArg<ArcRuntimePtr,
                  "const ::circt::arc::runtime::FmtDescriptor *">:$fmt,
    Variadic<AnyType>:$values
  );
}

def RuntimeCallGetStdoutStreamOp : ArcRuntimeCallOp<"get_stdout_stream"> {
  let description = "Return the standard output stream.";
  let results = (outs ArcRuntimeRes<ArcRuntimePtr, "uint8_t *">:$stream);
}

def RuntimeCallGetStderrStreamOp : ArcRuntimeCallOp<"get_stderr_stream"> {
  let description = "Return the standard error stream.";
  let results = (outs ArcRuntimeRes<ArcRuntimePtr, "uint8_t *">:$stream);
}

def RuntimeCallSwapTraceBufferOp : ArcRuntimeCallOp<"swap_trace_buffer"> {
  let description = [{
    Release the active trace buffer and request an empty new buffer.

    Invoked by the model to signal that the currently active trace buffer,
    referenced by `modelState->traceBuffer` is ready for processing and
    contains `modelState->traceBufferSize` valid uint64_t words.

    The runtime must return a pointer to a valid storage of at least
    `traceBufferCapacity` x uint64_t size, which will become the new active
    trace buffer.
  }];
  let arguments = (ins ArcRuntimeModelState</*isMutable=*/0>:$modelState);
  let results = (outs ArcRuntimeRes<ArcRuntimePtr, "uint64_t *", [
    ArcRuntimeNoAlias, ArcRuntimeNoUndef, ArcRuntimeNonNull, ArcRuntimeAlign<8>
  ]>:$buffer);
}

#endif // CIRCT_DIALECT_ARC_ARCRUNTIMECALLS_TD

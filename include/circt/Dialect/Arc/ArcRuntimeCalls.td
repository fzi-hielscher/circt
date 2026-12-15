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
// (`-gen-arc-runtime-call-lowering`) as well as the runtime's `APICallbacks`
// struct used for binding the functions to the JIT
// (`-gen-arc-runtime-api-callbacks`) from these definitions.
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
    Allocate and initialize the state of a new model instance. `model` points
    to the model's `ArcRuntimeModelInfo`, `args` is a null-terminated string of
    implementation specific options or null.
  }];
  let arguments = (ins
    ArcRuntimeArg<ArcRuntimePtr, "const ArcRuntimeModelInfo *">:$model,
    ArcRuntimeArg<ArcRuntimePtr, "const char *">:$args
  );
  let results = (outs ArcRuntimeRes<ArcRuntimeContext, "uint8_t *", [
    ArcRuntimeNoAlias, ArcRuntimeNoUndef, ArcRuntimeNonNull,
    ArcRuntimeAlign<16>
  ]>:$state);
}

def RuntimeCallDeleteInstanceOp : ArcRuntimeCallOp<"delete_instance"> {
  let description = [{
    Destroy and deallocate the state of a model instance.
  }];
  // Deallocates the state, so the model state attributes do not apply.
  let arguments = (ins ArcRuntimeArg<ArcRuntimeContext, "uint8_t *">:$state);
}

class ArcRuntimeLifecycleCallOp<string name, string desc>
  : ArcRuntimeCallOp<name> {
  let description = desc # [{
    Returns the instance's termination status.
  }];
  let arguments = (ins ArcRuntimeModelState<>:$state);
  let results = (outs ArcRuntimeRes<ArcRuntimeI64, "uint64_t">:$status);
}

def RuntimeCallInitializeOp : ArcRuntimeLifecycleCallOp<"initialize", [{
  Run the model's initial procedures.
}]>;
def RuntimeCallEvalOp : ArcRuntimeLifecycleCallOp<"eval", [{
  Evaluate one step of the model.
}]>;
def RuntimeCallRunOp : ArcRuntimeLifecycleCallOp<"run", [{
  Run the model until it terminates or goes quiescent.
}]>;
def RuntimeCallFinalizeOp : ArcRuntimeLifecycleCallOp<"finalize", [{
  Run the model's final procedures.
}]>;

def RuntimeCallFormatOp : ArcRuntimeCallOp<"format"> {
  let description = [{
    Print a formatted string to stdout. `fmt` points to an array of
    `FmtDescriptor` objects, the values to format are passed as variadic
    arguments.
  }];
  let arguments = (ins
    ArcRuntimeArg<ArcRuntimePtr,
                  "const ::circt::arc::runtime::FmtDescriptor *">:$fmt,
    Variadic<AnyType>:$values
  );
}

def RuntimeCallFormatToStreamOp : ArcRuntimeCallOp<"format_to_stream"> {
  let description = [{
    Print a formatted string to the given stream. `fmt` points to an array of
    `FmtDescriptor` objects, the values to format are passed as variadic
    arguments.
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
    Release the active trace buffer of the instance and return a pointer to
    an empty new buffer.
  }];
  let arguments = (ins ArcRuntimeModelState</*isMutable=*/0>:$state);
  let results = (outs ArcRuntimeRes<ArcRuntimePtr, "uint64_t *", [
    ArcRuntimeNoAlias, ArcRuntimeNoUndef, ArcRuntimeNonNull, ArcRuntimeAlign<8>
  ]>:$buffer);
}

#endif // CIRCT_DIALECT_ARC_ARCRUNTIMECALLS_TD

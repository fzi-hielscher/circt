//===- ArcAttributes.td - Attributes for Arc dialect -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_ARCATTRIBUTES_TD
#define CIRCT_DIALECT_ARC_ARCATTRIBUTES_TD

include "circt/Dialect/Arc/ArcDialect.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/EnumAttr.td"

def TraceTapAttr : AttrDef<ArcDialect, "TraceTap"> {
  let mnemonic = "trace_tap";
  let summary = "Metadata of a signal with trace instrumentation";
  let parameters = (ins
      "mlir::TypeAttr":$sigType,
      "uint64_t":$stateOffset,
      "mlir::ArrayAttr":$names);
  let assemblyFormat = "`<` $sigType `,` $stateOffset `,` $names `>`";
}

def TraceTapArrayAttr : TypedArrayAttrBase<TraceTapAttr,
                                           "Array of trace metadata"> {}

def StateKindInput : I32EnumAttrCase<"Input", 0, "input">;
def StateKindOutput : I32EnumAttrCase<"Output", 1, "output">;
def StateKindRegister : I32EnumAttrCase<"Register", 2, "register">;
def StateKindWire : I32EnumAttrCase<"Wire", 3, "wire">;
def StateKindMemory : I32EnumAttrCase<"Memory", 4, "memory">;
def StateKind : I32EnumAttr<"StateKind", "kind of a state in a model",
    [StateKindInput, StateKindOutput, StateKindRegister, StateKindWire,
     StateKindMemory]> {
  let cppNamespace = "circt::arc";
  let genSpecializedAttr = 0;
}

def StateInfoAttr : AttrDef<ArcDialect, "StateInfo"> {
  let mnemonic = "state_info";
  let summary = "Metadata of a state in a model's state struct";
  let description = [{
    Describes a state stored in field `field` of a model's state struct. The
    `kind` is one of `input`, `output`, `register`, `wire`, or `memory`. The
    state is visible under all of its `names`. A state with trace
    instrumentation refers to the model's trace tap at index `tap`.

    The state allocation creates this metadata symbolically, without any
    knowledge of the memory layout. The layout lowering resolves the `offset` of
    the state within the model state, the `numBits` it occupies, and for
    arrays of integers (such as memories) the `stride` between consecutive
    elements. For such arrays `numBits` is the width of one element.
  }];
  let parameters = (ins
    "uint32_t":$field,
    EnumParameter<StateKind>:$kind,
    "mlir::ArrayAttr":$names,
    OptionalParameter<"std::optional<uint64_t>">:$tap,
    OptionalParameter<"std::optional<uint64_t>">:$offset,
    OptionalParameter<"std::optional<uint64_t>">:$numBits,
    OptionalParameter<"std::optional<uint64_t>">:$stride);
  let assemblyFormat = "`<` struct(params) `>`";
}

#endif // CIRCT_DIALECT_ARC_ARCATTRIBUTES_TD

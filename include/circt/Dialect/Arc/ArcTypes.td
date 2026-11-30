//===- ArcTypes.td - Arc dialect types ---------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_ARCTYPES_TD
#define CIRCT_DIALECT_ARC_ARCTYPES_TD

include "circt/Dialect/Arc/ArcDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "circt/Dialect/HW/HWTypeInterfaces.td"

class ArcTypeDef<string name, list<Trait> traits = []> :
  TypeDef<ArcDialect, name, traits> { }

def MemoryType : ArcTypeDef<"Memory"> {
  let mnemonic = "memory";
  let parameters = (ins "unsigned":$numWords,
                        "::mlir::IntegerType":$wordType,
                        "::mlir::IntegerType":$addressType);
  let assemblyFormat = "`<` $numWords `x` $wordType `,` $addressType `>`";
}

def ContextType : ArcTypeDef<"Context"> {
  let summary = "Generic model instance context";
  let description = [{
    A handle to the runtime context of a model instance.
    At compile-time it is not tied to a specific model and may be used to
    refer to an instance within a function shared between models.
  }];
  let mnemonic = "context";
}

def SimModelInstance : ArcTypeDef<"SimModelInstance"> {
  let mnemonic = "sim.instance";
  let parameters = (ins "mlir::FlatSymbolRefAttr":$model);
  let assemblyFormat = "`<` $model `>`";
}

def CoroutinePCType : ArcTypeDef<"CoroutinePC"> {
  let summary = "Program counter of a coroutine";
  let description = [{
    An opaque program counter value indicating where to resume execution of a
    coroutine. The concrete size is determined by lowering.
  }];
  let mnemonic = "coroutine_pc";
  let parameters = (ins "mlir::FlatSymbolRefAttr":$coroutine);
  let assemblyFormat = "`<` $coroutine `>`";
}

def CoroutineStateType : ArcTypeDef<"CoroutineState"> {
  let summary = "State persisted between re-entries into a coroutine";
  let description = [{
    An opaque value representing the local state within a coroutine that
    persists between re-entries into that coroutine. The concrete layout is
    determined by lowering and is likely a union of structs, with each struct
    corresponding to a unique resumption block in the coroutine.
  }];
  let mnemonic = "coroutine_state";
  let parameters = (ins "mlir::FlatSymbolRefAttr":$coroutine);
  let assemblyFormat = "`<` $coroutine `>`";
}

def RefKindLocal : I32EnumAttrCase<"Local", 0, "local">;
def RefKindState : I32EnumAttrCase<"State", 1, "state">;
def RefKindTracedState : I32EnumAttrCase<"TracedState", 2, "traced_state">;
def RefKindReadonly : I32EnumAttrCase<"Readonly", 3, "readonly">;
def RefKind : I32EnumAttr<"RefKind", "owner of the memory behind a reference",
    [RefKindLocal, RefKindState, RefKindTracedState, RefKindReadonly]> {
  let cppNamespace = "circt::arc";
  let genSpecializedAttr = 0;
}

def RefType : ArcTypeDef<"Ref"> {
  let summary = "reference to a value in memory";
  let description = [{
    A reference (pointer) to a value of the wrapped type stored in memory. The
    value is laid out in memory according to the Arc data layout. The kind of a
    reference identifies the owner of the referenced memory:

    - `local`: a buffer owned by the IR, created by `arc.ref.alloc`.
    - `state`: memory in the model state owned by the model instance.
    - `traced_state`: memory in the model state that may cover traced signals.
      Every write through such a reference is recorded by trace
      instrumentation. A reference that is narrowed to untraced data may be
      refined to `state`.
    - `readonly`: an immutable borrow of memory of any other kind, or a
      reference to a constant created by `arc.ref.get_global`. Writing through
      the reference is not allowed, but the referenced memory may still change
      through other references.

    References derived from another reference, for example array elements or
    struct fields, have the same kind as the reference they are derived from.
  }];
  let mnemonic = "ref";
  let parameters = (ins "::mlir::Type":$type, EnumParameter<RefKind>:$kind);
  let assemblyFormat = "`<` $type `,` $kind `>`";
  let genVerifyDecl = 1;

  let builders = [
    TypeBuilderWithInferredContext<(ins "::mlir::Type":$type,
                                        "RefKind":$kind), [{
      return $_get(type.getContext(), type, kind);
    }]>
  ];

  let extraClassDeclaration = [{
    /// Return whether values may be written through this reference.
    bool isWritable() const {
      return getKind() != RefKind::Readonly;
    }

    /// Return whether this reference points into the model state.
    bool isState() const {
      return getKind() == RefKind::State ||
             getKind() == RefKind::TracedState;
    }

    /// Return a reference of the same kind to a value of type `type`.
    RefType withType(::mlir::Type type) const {
      return RefType::get(type, getKind());
    }

    /// Return a reference to the same type with a different kind.
    RefType withKind(RefKind kind) const {
      return RefType::get(getType(), kind);
    }
  }];
}

// A reference to a value whose type satisfies `pred`.
class RefOf<Pred pred, string summary> : Type<
  And<[
    CPred<"::llvm::isa<::circt::arc::RefType>($_self)">,
    SubstLeaves<"$_self",
                "::llvm::cast<::circt::arc::RefType>($_self).getType()", pred>
  ]>,
  "reference to " # summary, "::circt::arc::RefType">;

def StateRefType : Type<
  And<[
    CPred<"::llvm::isa<::circt::arc::RefType>($_self)">,
    CPred<"::llvm::cast<::circt::arc::RefType>($_self).isState()">
  ]>,
  "reference into the model state", "::circt::arc::RefType">;

// A reference into the model state to a value whose type satisfies `pred`.
class StateRefOf<Pred pred, string summary> : Type<
  And<[
    CPred<"::llvm::isa<::circt::arc::RefType>($_self)">,
    CPred<"::llvm::cast<::circt::arc::RefType>($_self).isState()">,
    SubstLeaves<"$_self",
                "::llvm::cast<::circt::arc::RefType>($_self).getType()", pred>
  ]>,
  "reference into the model state to " # summary, "::circt::arc::RefType">;

def ArrayRefType : RefOf<CPred<"::llvm::isa<::circt::hw::ArrayType>($_self)">,
                         "an array">;

#endif // CIRCT_DIALECT_ARC_ARCTYPES_TD

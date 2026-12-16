//===- ArcRuntimeCallBase.td - Arc runtime call classes ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Classes describing operations which map one-to-one to the `arcRuntimeIR_*`
// functions of the ArcRuntime library. See `ArcRuntimeCalls.td`.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_ARCRUNTIMECALLBASE_TD
#define CIRCT_DIALECT_ARC_ARCRUNTIMECALLBASE_TD

include "circt/Dialect/Arc/ArcOps.td"
include "circt/Dialect/Arc/ArcTypes.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

//===----------------------------------------------------------------------===//
// Runtime ABI Description
//===----------------------------------------------------------------------===//

// A type crossing the runtime ABI. Pairs the type constraint used for the
// operation's operand or result with the builder of the LLVM type used in the
// runtime function's signature. `$_ctxt` is substituted with an
// `MLIRContext *`.
class ArcRuntimeABIType<Type type, string llvmTypeBuilder> {
  Type mlirType = type;
  string llvmBuilder = llvmTypeBuilder;
}

// The handle of a model instance. Identifies the instance to the runtime and
// aliases the entire model state.
def ArcRuntimeContext : ArcRuntimeABIType<ContextType,
  "::mlir::LLVM::LLVMPointerType::get($_ctxt)">;
// Any other pointer.
def ArcRuntimePtr : ArcRuntimeABIType<LLVM_AnyPointer,
  "::mlir::LLVM::LLVMPointerType::get($_ctxt)">;
def ArcRuntimeI64 : ArcRuntimeABIType<I64,
  "::mlir::IntegerType::get($_ctxt, 64)">;

// An LLVM parameter or result attribute added to the runtime function's
// declaration. `$_builder` is substituted with a `Builder`.
class ArcRuntimeParamAttr<string name,
                          string value = "$_builder.getUnitAttr()"> {
  string attrName = name;
  string valueBuilder = value;
}

def ArcRuntimeNoAlias   : ArcRuntimeParamAttr<"llvm.noalias">;
def ArcRuntimeNoCapture : ArcRuntimeParamAttr<"llvm.nocapture">;
def ArcRuntimeNoFree    : ArcRuntimeParamAttr<"llvm.nofree">;
def ArcRuntimeNoUndef   : ArcRuntimeParamAttr<"llvm.noundef">;
def ArcRuntimeNonNull   : ArcRuntimeParamAttr<"llvm.nonnull">;
def ArcRuntimeReadOnly  : ArcRuntimeParamAttr<"llvm.readonly">;
class ArcRuntimeAlign<int alignment> : ArcRuntimeParamAttr<"llvm.align",
  "$_builder.getI64IntegerAttr(" # alignment # ")">;

// Common description of a parameter or result of a runtime function.
class ArcRuntimeABIValue<ArcRuntimeABIType abi, string cppTy,
                         list<ArcRuntimeParamAttr> attrs> {
  ArcRuntimeABIType abiType = abi;
  // The C++ type used in the runtime library's function signature.
  string cppType = cppTy;
  list<ArcRuntimeParamAttr> paramAttrs = attrs;
}

// An operand of a runtime call operation, passed as a parameter to the
// runtime function. A trailing `Variadic<...>` operand (without this wrapper)
// is passed as C variadic arguments.
class ArcRuntimeArg<ArcRuntimeABIType abi, string cppTy,
                    list<ArcRuntimeParamAttr> attrs = [], string desc = "">
  : Arg<abi.mlirType, desc>, ArcRuntimeABIValue<abi, cppTy, attrs>;

// The result of a runtime call operation. Operations without a result map to
// `void` functions.
class ArcRuntimeRes<ArcRuntimeABIType abi, string cppTy,
                    list<ArcRuntimeParamAttr> attrs = [], string desc = "">
  : Res<abi.mlirType, desc>, ArcRuntimeABIValue<abi, cppTy, attrs>;

// The model state of an instance, passed to a runtime function.
//
// TODO: The context aliases the entire model state, even though most runtime
// functions do not access it. Find a way to express this, both in the
// operation's memory effects and in the LLVM declaration.
class ArcRuntimeModelState<bit isMutable = 1> : ArcRuntimeArg<
  ArcRuntimeContext, !if(isMutable, "uint8_t *", "const uint8_t *"),
  !listconcat([ArcRuntimeNoCapture, ArcRuntimeNoFree, ArcRuntimeNoAlias],
              !if(isMutable, [], [ArcRuntimeReadOnly])),
  "model state">;

// A call to the `arcRuntimeIR_<camelCase(name)>` function of the runtime
// library. `name` is given in snake_case. The operation's C++ class, the
// symbol name, and the members of the `APICallbacks` struct are derived from
// it. The operation's description is used as the documentation of the runtime
// function's prototype. For example, `alloc_instance` maps to `arc.runtime_call.alloc_instance`,
// `arcRuntimeIR_allocInstance`, `fnAllocInstance`, and
// `symNameAllocInstance`.
class ArcRuntimeCallOp<string name, list<Trait> traits = []>
  : ArcOp<"runtime_call." # name, traits> {
  string runtimeName = name;
  let summary = "Call the `" # name # "` function of the runtime library";
  let assemblyFormat = [{
    operands attr-dict `:` functional-type(operands, results)
  }];
}

#endif // CIRCT_DIALECT_ARC_ARCRUNTIMECALLBASE_TD

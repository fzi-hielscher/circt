//===- ArcDialect.cpp - Arc dialect implementation ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcDialect.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcTypes.h"
#include "circt/Dialect/HW/HWOps.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Transforms/InliningUtils.h"

using namespace circt;
using namespace arc;

namespace {
/// This class defines the interface for handling inlining with Arc operations.
struct ArcInlinerInterface : public mlir::DialectInlinerInterface {
  using mlir::DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(Operation *call, Operation *callable,
                       bool wouldBeCloned) const override {
    return isa<CallOp>(call);
  }
  bool isLegalToInline(Region *dest, Region *src, bool wouldBeCloned,
                       IRMapping &valueMapping) const override {
    // TODO
    return false;
  }
  bool isLegalToInline(Operation *op, Region *dest, bool wouldBeCloned,
                       IRMapping &valueMapping) const override {
    // TODO
    return false;
  }
  void handleTerminator(Operation *op,
                        mlir::ValueRange valuesToRepl) const override {
    assert(isa<arc::OutputOp>(op)); // arc does not have another terminator op
    for (auto [from, to] : llvm::zip(valuesToRepl, op->getOperands()))
      from.replaceAllUsesWith(to);
  }
};

/// Print large reference types under an alias, such that the state struct of a
/// model is printed only once at the top of the module instead of at every
/// access to the model state.
struct ArcOpAsmDialectInterface : public mlir::OpAsmDialectInterface {
  using OpAsmDialectInterface::OpAsmDialectInterface;

  /// The minimum number of struct fields for a reference to get an alias.
  static constexpr unsigned kMinAliasedFields = 4;

  AliasResult getAlias(Type type, raw_ostream &os) const override {
    auto refType = dyn_cast<RefType>(type);
    if (!refType)
      return AliasResult::NoAlias;
    auto structType = dyn_cast<hw::StructType>(refType.getType());
    if (!structType || structType.getElements().size() < kMinAliasedFields)
      return AliasResult::NoAlias;
    os << (refType.isState() ? "arc_state" : "arc_struct_ref");
    return AliasResult::OverridableAlias;
  }
};
} // end anonymous namespace

void ArcDialect::initialize() {
  registerTypes();
  registerAttributes();
  // Register interface implementations.
  addInterfaces<ArcInlinerInterface, ArcOpAsmDialectInterface>();
}

/// Registered hook to materialize a single constant operation from a given
/// attribute value with the desired resultant type. This method should use
/// the provided builder to create the operation without changing the
/// insertion position. The generated operation is expected to be constant
/// like, i.e. single result, zero operands, non side-effecting, etc. On
/// success, this hook should return the value generated to represent the
/// constant value. Otherwise, it should return null on failure.
Operation *ArcDialect::materializeConstant(OpBuilder &builder, Attribute value,
                                           Type type, Location loc) {
  // Integer constants.
  if (auto intType = dyn_cast<IntegerType>(type))
    if (auto attrValue = dyn_cast<IntegerAttr>(value))
      return hw::ConstantOp::create(builder, loc, type, attrValue);

  // Parameter expressions materialize into hw.param.value.
  auto *parentOp = builder.getBlock()->getParentOp();
  auto curModule = dyn_cast<hw::HWModuleOp>(parentOp);
  if (!curModule)
    curModule = parentOp->getParentOfType<hw::HWModuleOp>();
  if (curModule && isValidParameterExpression(value, curModule))
    return hw::ParamValueOp::create(builder, loc, type, value);

  return nullptr;
}

#include "circt/Dialect/Arc/ArcDialect.cpp.inc"
#include "circt/Dialect/Arc/ArcEnums.cpp.inc"

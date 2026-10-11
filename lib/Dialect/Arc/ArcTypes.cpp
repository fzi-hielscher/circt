//===- ArcTypes.cpp -------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcTypes.h"
#include "circt/Dialect/Arc/ArcDataLayout.h"
#include "circt/Dialect/Arc/ArcDialect.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Seq/SeqTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace circt;
using namespace arc;
using namespace mlir;

static ParseResult parseXInDimList(AsmParser &p, Type &elementType);
static void printXInDimList(AsmPrinter &p, Type elementType);

#define GET_TYPEDEF_CLASSES
#include "circt/Dialect/Arc/ArcTypes.cpp.inc"

LogicalResult
StateType::verify(llvm::function_ref<InFlightDiagnostic()> emitError,
                  Type innerType) {
  // A coroutine's program counter and persistent state have a layout that is
  // only fixed once coroutines are lowered. Permit them as state types with a
  // deferred bit width; lowering later replaces them with concrete types.
  if (isa<CoroutinePCType, CoroutineStateType>(innerType))
    return success();
  if (!ArcDataLayout::isStorable(innerType))
    return emitError() << "state type must be storable in memory; got "
                       << innerType;
  return success();
}

size_t ArrayRefType::getNumElements() const { return getSize(); }

std::optional<int64_t> ArrayRefType::getBitWidth() const {
  auto elementBitWidth = hw::getBitWidth(getElementType());
  if (elementBitWidth < 0)
    return std::nullopt;
  int64_t numElements = getNumElements();
  if (numElements < 0)
    return std::nullopt;
  return numElements * elementBitWidth;
}

ShapedType ArrayRefType::cloneWith(std::optional<ArrayRef<int64_t>> shape,
                                   Type elementType) const {
  llvm_unreachable("ArrayRefType::cloneWith not implemented!");
}

bool ArrayRefType::hasRank() const { return true; }

ArrayRef<int64_t> ArrayRefType::getShape() const {
  const uint64_t &size = getImpl()->size;
  return ArrayRef<int64_t>(reinterpret_cast<const int64_t *>(&size), 1);
}

static ParseResult parseXInDimList(AsmParser &p, Type &elementType) {
  return failure(p.parseXInDimensionList() || p.parseType(elementType));
}

static void printXInDimList(AsmPrinter &p, Type elementType) {
  p << "x" << elementType;
}

LogicalResult
ArrayRefType::verify(llvm::function_ref<InFlightDiagnostic()> emitError,
                     Type elementType, uint64_t size) {
  if (size == 0) {
    return emitError() << "must have nonzero element count";
  }
  return success();
}

void ArcDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "circt/Dialect/Arc/ArcTypes.cpp.inc"
      >();
}

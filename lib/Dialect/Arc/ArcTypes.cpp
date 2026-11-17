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

#define GET_TYPEDEF_CLASSES
#include "circt/Dialect/Arc/ArcTypes.cpp.inc"

LogicalResult
RefType::verify(llvm::function_ref<InFlightDiagnostic()> emitError, Type type,
                RefKind kind) {
  // A coroutine's program counter and persistent state have a layout that is
  // only fixed once coroutines are lowered. Permit them in states; lowering
  // later replaces them with concrete types.
  if (isa<CoroutinePCType, CoroutineStateType>(type))
    return success();
  if (!ArcDataLayout::isStorable(type))
    return emitError() << "referenced type must be storable in memory; got "
                       << type;
  return success();
}

void ArcDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "circt/Dialect/Arc/ArcTypes.cpp.inc"
      >();
}

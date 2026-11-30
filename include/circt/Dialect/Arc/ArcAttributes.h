//===- ArcAttributes.h - Declare Arc dialect attributes ----------*- C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_ARCATTRIBUTES_H
#define CIRCT_DIALECT_ARC_ARCATTRIBUTES_H

#include "circt/Dialect/Arc/ArcDialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#define GET_ATTRDEF_CLASSES
#include "circt/Dialect/Arc/ArcAttributes.h.inc"

namespace circt {
namespace arc {

/// Unit attribute on a function argument that holds a buffer allocated by the
/// caller for the function to write one of its results to. The buffer is not
/// read by the function before it is written, and does not alias any other
/// argument.
inline constexpr llvm::StringLiteral kSRetAttrName = "arc.sret";

} // namespace arc
} // namespace circt

#endif // CIRCT_DIALECT_ARC_ARCATTRIBUTES_H

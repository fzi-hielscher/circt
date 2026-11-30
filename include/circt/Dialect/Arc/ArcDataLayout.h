//===- ArcDataLayout.h - Memory layout of Arc state and buffers -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the ArcDataLayout helper, the single source of truth for
// how values are laid out in the simulation state and in buffers. Leaf types
// are sized according to the closest MLIR data layout (i.e., the DLTI spec on
// the surrounding module). Aggregates are laid out in declaration order: the
// first struct field and array element 0 are placed at the lowest address,
// with natural alignment and padding.
//
// A `!sim.variant` is laid out as an integer tag at offset 0, followed by a
// payload area shared by all alternatives. The tag stores the index of the held
// alternative plus one; zero indicates a valueless variant. Thus zeroed memory
// holds a valueless variant.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_ARCDATALAYOUT_H
#define CIRCT_DIALECT_ARC_ARCDATALAYOUT_H

#include "circt/Dialect/Arc/ArcTypes.h"
#include "circt/Dialect/Sim/SimTypes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/DenseMap.h"

#include <cstdint>
#include <optional>

namespace circt {
namespace arc {

/// The size and alignment of a type in memory, both in bytes. The size is
/// always a multiple of the alignment, such that consecutive values of the
/// type can be placed at a stride of `size` bytes.
struct TypeLayout {
  uint64_t size = 0;
  uint64_t alignment = 1;

  bool operator==(const TypeLayout &other) const {
    return size == other.size && alignment == other.alignment;
  }
};

/// Computes the memory layout of types stored in the simulation state or in
/// buffers. All queries are fallible and return `std::nullopt` if a type cannot
/// be stored in memory.
class ArcDataLayout {
public:
  /// The maximum alignment the simulation state storage guarantees. The state
  /// storage is allocated with this alignment and states requiring a larger
  /// alignment cannot be allocated.
  static constexpr uint64_t kMaxAlignment = 16;

  /// Create a data layout for the closest layout scope enclosing `scope`. This
  /// honors the DLTI spec on the surrounding module.
  explicit ArcDataLayout(mlir::Operation *scope);

  /// Check whether a value of `type` can be stored in memory. This is a
  /// target-independent check that is suitable for type verifiers.
  static bool isStorable(mlir::Type type);

  /// Return the layout of `type`.
  std::optional<TypeLayout> getTypeLayout(mlir::Type type);

  /// Return the size of `type` in bytes, including tail padding.
  std::optional<uint64_t> getTypeSize(mlir::Type type);

  /// Return the alignment of `type` in bytes.
  std::optional<uint64_t> getTypeAlignment(mlir::Type type);

  /// Return the byte offset of field `index` of a struct, of element `index`
  /// of an array, or of the payload of alternative `index` of a variant.
  std::optional<uint64_t> getFieldOffset(mlir::Type type, unsigned index);

  /// Return the integer type used to store the tag of a variant. It is wide
  /// enough to hold every alternative index plus one. This is a
  /// target-independent property of the variant type.
  static mlir::IntegerType getVariantTagType(sim::VariantType type);

  /// Return the distance in bytes between consecutive elements of an array.
  std::optional<uint64_t> getArrayStride(mlir::Type type);

  /// Return the layout LLVM uses for `type` after the HWToLLVM type conversion.
  /// This differs from `getTypeLayout` since HWToLLVM reverses the order of
  /// struct fields and lowers unions to byte arrays.
  ///
  /// This is transitional: as long as some aggregates are still accessed
  /// through HWToLLVM types, state slots must be large enough for both
  /// layouts. It will be removed once Arc no longer uses HWToLLVM to lower
  /// aggregates.
  std::optional<TypeLayout> getLegacyLLVMTypeLayout(mlir::Type type);

  /// Return the layout of a state slot holding a value of `type`. The slot is
  /// large and aligned enough for both `getTypeLayout` and
  /// `getLegacyLLVMTypeLayout`.
  std::optional<TypeLayout> getStateLayout(mlir::Type type);

  /// Return the distance in bytes between consecutive words of a memory.
  std::optional<uint64_t> getMemoryStride(MemoryType type);

  /// Return the underlying MLIR data layout.
  mlir::DataLayout &getMLIRDataLayout() { return dataLayout; }

private:
  std::optional<TypeLayout> getLeafLayout(mlir::Type type);
  std::optional<TypeLayout> computeTypeLayout(mlir::Type type);
  std::optional<TypeLayout> computeLegacyLLVMTypeLayout(mlir::Type type);

  mlir::DataLayout dataLayout;
  llvm::DenseMap<mlir::Type, std::optional<TypeLayout>> layoutCache;
  llvm::DenseMap<mlir::Type, std::optional<TypeLayout>> legacyLayoutCache;
};

} // namespace arc
} // namespace circt

#endif // CIRCT_DIALECT_ARC_ARCDATALAYOUT_H

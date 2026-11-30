//===- ArcDataLayout.cpp - Memory layout of Arc state and buffers ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcDataLayout.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Seq/SeqTypes.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace circt;
using namespace arc;

/// Return the element type and number of elements if `type` is an array.
static std::optional<std::pair<Type, uint64_t>> getArrayShape(Type type) {
  if (auto arrayType = dyn_cast<hw::ArrayType>(type))
    return std::make_pair(arrayType.getElementType(),
                          uint64_t(arrayType.getNumElements()));
  return std::nullopt;
}

/// Lay out an array of `numElements` elements with the given element layout.
static TypeLayout layoutArray(TypeLayout element, uint64_t numElements) {
  return {element.size * numElements, element.alignment};
}

/// Lay out a sequence of fields in the given order, inserting padding to align
/// each field. Populates `offsets` with the byte offset of each field if
/// non-null.
static TypeLayout layoutFields(ArrayRef<TypeLayout> fields,
                               SmallVectorImpl<uint64_t> *offsets = nullptr) {
  uint64_t size = 0;
  uint64_t alignment = 1;
  for (auto field : fields) {
    size = llvm::alignTo(size, field.alignment);
    if (offsets)
      offsets->push_back(size);
    size += field.size;
    alignment = std::max(alignment, field.alignment);
  }
  return {llvm::alignTo(size, alignment), alignment};
}

/// Lay out a variant with the given tag and alternative layouts. Populates
/// `payloadOffset` with the byte offset of the payload if non-null.
static TypeLayout layoutVariant(TypeLayout tag,
                                ArrayRef<TypeLayout> alternatives,
                                uint64_t *payloadOffset = nullptr) {
  uint64_t payloadSize = 0;
  uint64_t payloadAlignment = 1;
  for (auto alternative : alternatives) {
    payloadSize = std::max(payloadSize, alternative.size);
    payloadAlignment = std::max(payloadAlignment, alternative.alignment);
  }
  uint64_t offset = llvm::alignTo(tag.size, payloadAlignment);
  if (payloadOffset)
    *payloadOffset = offset;
  uint64_t alignment = std::max(tag.alignment, payloadAlignment);
  return {llvm::alignTo(offset + payloadSize, alignment), alignment};
}

ArcDataLayout::ArcDataLayout(Operation *scope)
    : dataLayout(DataLayout::closest(scope)) {}

IntegerType ArcDataLayout::getVariantTagType(sim::VariantType type) {
  uint64_t numTags = type.getAlternatives().size() + 1;
  unsigned width = numTags <= (1u << 8) ? 8 : numTags <= (1u << 16) ? 16 : 32;
  return IntegerType::get(type.getContext(), width);
}

bool ArcDataLayout::isStorable(Type type) {
  if (isa<IntegerType, seq::ClockType>(type))
    return true;
  if (auto shape = getArrayShape(type))
    return isStorable(shape->first);
  if (auto structType = dyn_cast<hw::StructType>(type))
    return llvm::all_of(structType.getElements(),
                        [](auto field) { return isStorable(field.type); });
  if (auto unionType = dyn_cast<hw::UnionType>(type))
    return llvm::all_of(unionType.getElements(),
                        [](auto field) { return isStorable(field.type); });
  if (auto variantType = dyn_cast<sim::VariantType>(type))
    return llvm::all_of(variantType.getAlternatives(),
                        [](auto alt) { return isStorable(alt.type); });
  return false;
}

std::optional<TypeLayout> ArcDataLayout::getTypeLayout(Type type) {
  if (auto it = layoutCache.find(type); it != layoutCache.end())
    return it->second;
  auto layout = computeTypeLayout(type);
  layoutCache.insert({type, layout});
  return layout;
}

std::optional<uint64_t> ArcDataLayout::getTypeSize(Type type) {
  if (auto layout = getTypeLayout(type))
    return layout->size;
  return std::nullopt;
}

std::optional<uint64_t> ArcDataLayout::getTypeAlignment(Type type) {
  if (auto layout = getTypeLayout(type))
    return layout->alignment;
  return std::nullopt;
}

std::optional<uint64_t> ArcDataLayout::getFieldOffset(Type type,
                                                      unsigned index) {
  if (auto shape = getArrayShape(type)) {
    if (index >= shape->second)
      return std::nullopt;
    auto stride = getArrayStride(type);
    if (!stride)
      return std::nullopt;
    return index * *stride;
  }

  if (auto structType = dyn_cast<hw::StructType>(type)) {
    auto elements = structType.getElements();
    if (index >= elements.size())
      return std::nullopt;
    SmallVector<TypeLayout> fields;
    for (auto field : elements.take_front(index + 1)) {
      auto layout = getTypeLayout(field.type);
      if (!layout)
        return std::nullopt;
      fields.push_back(*layout);
    }
    SmallVector<uint64_t> offsets;
    layoutFields(fields, &offsets);
    return offsets.back();
  }

  // All alternatives of a variant share the payload area.
  if (auto variantType = dyn_cast<sim::VariantType>(type)) {
    if (index >= variantType.getAlternatives().size())
      return std::nullopt;
    auto tag = getTypeLayout(getVariantTagType(variantType));
    if (!tag)
      return std::nullopt;
    SmallVector<TypeLayout> alternatives;
    for (auto alt : variantType.getAlternatives()) {
      auto layout = getTypeLayout(alt.type);
      if (!layout)
        return std::nullopt;
      alternatives.push_back(*layout);
    }
    uint64_t payloadOffset;
    layoutVariant(*tag, alternatives, &payloadOffset);
    return payloadOffset;
  }

  return std::nullopt;
}

std::optional<uint64_t> ArcDataLayout::getArrayStride(Type type) {
  auto shape = getArrayShape(type);
  if (!shape)
    return std::nullopt;
  return getTypeSize(shape->first);
}

std::optional<TypeLayout> ArcDataLayout::getLegacyLLVMTypeLayout(Type type) {
  if (auto it = legacyLayoutCache.find(type); it != legacyLayoutCache.end())
    return it->second;
  auto layout = computeLegacyLLVMTypeLayout(type);
  legacyLayoutCache.insert({type, layout});
  return layout;
}

std::optional<TypeLayout> ArcDataLayout::getStateLayout(Type type) {
  auto layout = getTypeLayout(type);
  auto legacyLayout = getLegacyLLVMTypeLayout(type);
  if (!layout || !legacyLayout)
    return std::nullopt;
  uint64_t alignment = std::max(layout->alignment, legacyLayout->alignment);
  uint64_t size =
      llvm::alignTo(std::max(layout->size, legacyLayout->size), alignment);
  return TypeLayout{size, alignment};
}

std::optional<uint64_t> ArcDataLayout::getMemoryStride(MemoryType type) {
  return getTypeSize(type.getWordType());
}

std::optional<TypeLayout> ArcDataLayout::getLeafLayout(Type type) {
  if (auto intType = dyn_cast<IntegerType>(type)) {
    if (intType.getWidth() == 0)
      return TypeLayout{0, 1};
    // MLIR reports the number of bytes needed to store the integer. Pad this to
    // the integer's alignment to obtain the space it occupies in memory, like
    // LLVM's alloc size.
    uint64_t alignment = dataLayout.getTypeABIAlignment(type);
    uint64_t size = dataLayout.getTypeSize(type).getFixedValue();
    return TypeLayout{llvm::alignTo(size, alignment), alignment};
  }
  // Clocks are lowered to `i1`.
  if (isa<seq::ClockType>(type))
    return getLeafLayout(IntegerType::get(type.getContext(), 1));
  return std::nullopt;
}

std::optional<TypeLayout> ArcDataLayout::computeTypeLayout(Type type) {
  if (auto shape = getArrayShape(type)) {
    auto element = getTypeLayout(shape->first);
    if (!element)
      return std::nullopt;
    return layoutArray(*element, shape->second);
  }

  if (auto structType = dyn_cast<hw::StructType>(type)) {
    SmallVector<TypeLayout> fields;
    for (auto field : structType.getElements()) {
      auto layout = getTypeLayout(field.type);
      if (!layout)
        return std::nullopt;
      fields.push_back(*layout);
    }
    return layoutFields(fields);
  }

  // Unions are only accessed through HWToLLVM for now. Make them large enough
  // to hold any of their members in either layout.
  if (auto unionType = dyn_cast<hw::UnionType>(type)) {
    uint64_t size = 0;
    uint64_t alignment = 1;
    for (auto field : unionType.getElements()) {
      auto layout = getStateLayout(field.type);
      if (!layout)
        return std::nullopt;
      size = std::max(size, field.offset / 8 + layout->size);
      alignment = std::max(alignment, layout->alignment);
    }
    return TypeLayout{llvm::alignTo(size, alignment), alignment};
  }

  if (auto variantType = dyn_cast<sim::VariantType>(type)) {
    auto tag = getTypeLayout(getVariantTagType(variantType));
    if (!tag)
      return std::nullopt;
    SmallVector<TypeLayout> alternatives;
    for (auto alt : variantType.getAlternatives()) {
      auto layout = getTypeLayout(alt.type);
      if (!layout)
        return std::nullopt;
      alternatives.push_back(*layout);
    }
    return layoutVariant(*tag, alternatives);
  }

  return getLeafLayout(type);
}

std::optional<TypeLayout>
ArcDataLayout::computeLegacyLLVMTypeLayout(Type type) {
  // HWToLLVM preserves the element order of arrays.
  if (auto shape = getArrayShape(type)) {
    auto element = getLegacyLLVMTypeLayout(shape->first);
    if (!element)
      return std::nullopt;
    return layoutArray(*element, shape->second);
  }

  // HWToLLVM reverses the order of struct fields.
  if (auto structType = dyn_cast<hw::StructType>(type)) {
    SmallVector<TypeLayout> fields;
    for (auto field : llvm::reverse(structType.getElements())) {
      auto layout = getLegacyLLVMTypeLayout(field.type);
      if (!layout)
        return std::nullopt;
      fields.push_back(*layout);
    }
    return layoutFields(fields);
  }

  // HWToLLVM lowers unions to a byte array large enough for any member.
  if (auto unionType = dyn_cast<hw::UnionType>(type)) {
    uint64_t size = 0;
    for (auto field : unionType.getElements()) {
      auto layout = getLegacyLLVMTypeLayout(field.type);
      if (!layout)
        return std::nullopt;
      size = std::max(size, layout->size);
    }
    return TypeLayout{size, 1};
  }

  // Variants are never lowered through HWToLLVM.
  if (isa<sim::VariantType>(type))
    return getTypeLayout(type);

  return getLeafLayout(type);
}

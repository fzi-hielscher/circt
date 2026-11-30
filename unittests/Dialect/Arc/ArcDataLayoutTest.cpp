//===- ArcDataLayoutTest.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcDataLayout.h"
#include "circt/Dialect/Arc/ArcDialect.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Seq/SeqDialect.h"
#include "circt/Dialect/Seq/SeqTypes.h"
#include "circt/Dialect/Sim/SimDialect.h"
#include "circt/Dialect/Sim/SimTypes.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Target/LLVMIR/Import.h"
#include "llvm/IR/DataLayout.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace circt;
using namespace arc;

namespace {

/// Test fixture that builds a module carrying a fixed DLTI spec such that the
/// results are the same on any host.
class ArcDataLayoutTest : public ::testing::Test {
protected:
  ArcDataLayoutTest() {
    context.loadDialect<hw::HWDialect, seq::SeqDialect, sim::SimDialect,
                        arc::ArcDialect, LLVM::LLVMDialect, DLTIDialect>();
    module = ModuleOp::create(UnknownLoc::get(&context));
    llvm::DataLayout llvmDataLayout("e-p:64:64-i1:8-i8:8-i16:16-i32:32-i64:64-"
                                    "i128:128-n8:16:32:64-S128");
    auto spec = translateDataLayout(llvmDataLayout, &context);
    (*module)->setAttr(DLTIDialect::kDataLayoutAttrName, spec);
  }

  IntegerType intType(unsigned width) {
    return IntegerType::get(&context, width);
  }

  hw::StructType structType(ArrayRef<Type> types) {
    SmallVector<hw::StructType::FieldInfo> fields;
    for (auto [index, type] : llvm::enumerate(types))
      fields.push_back({StringAttr::get(&context, "f" + Twine(index)), type});
    return hw::StructType::get(&context, fields);
  }

  hw::UnionType unionType(ArrayRef<Type> types) {
    SmallVector<hw::UnionType::FieldInfo> fields;
    for (auto [index, type] : llvm::enumerate(types))
      fields.push_back(
          {StringAttr::get(&context, "f" + Twine(index)), type, 0});
    return hw::UnionType::get(&context, fields);
  }

  MLIRContext context;
  OwningOpRef<ModuleOp> module;
};

TEST_F(ArcDataLayoutTest, Integers) {
  ArcDataLayout dl(module.get());
  EXPECT_EQ(dl.getTypeLayout(intType(0)), (TypeLayout{0, 1}));
  EXPECT_EQ(dl.getTypeLayout(intType(1)), (TypeLayout{1, 1}));
  EXPECT_EQ(dl.getTypeLayout(intType(8)), (TypeLayout{1, 1}));
  EXPECT_EQ(dl.getTypeLayout(intType(9)), (TypeLayout{2, 2}));
  EXPECT_EQ(dl.getTypeLayout(intType(24)), (TypeLayout{4, 4}));
  EXPECT_EQ(dl.getTypeLayout(intType(32)), (TypeLayout{4, 4}));
  EXPECT_EQ(dl.getTypeLayout(intType(33)), (TypeLayout{8, 8}));
  EXPECT_EQ(dl.getTypeLayout(intType(64)), (TypeLayout{8, 8}));
  EXPECT_EQ(dl.getTypeLayout(intType(65)), (TypeLayout{16, 16}));
  EXPECT_EQ(dl.getTypeLayout(intType(128)), (TypeLayout{16, 16}));
  EXPECT_EQ(dl.getTypeLayout(intType(200)), (TypeLayout{32, 16}));
  EXPECT_EQ(dl.getTypeLayout(seq::ClockType::get(&context)),
            (TypeLayout{1, 1}));
}

TEST_F(ArcDataLayoutTest, Unsupported) {
  ArcDataLayout dl(module.get());
  auto indexType = IndexType::get(&context);
  EXPECT_FALSE(ArcDataLayout::isStorable(indexType));
  EXPECT_FALSE(dl.getTypeLayout(indexType));
  auto nested = hw::ArrayType::get(structType({intType(8), indexType}), 2);
  EXPECT_FALSE(ArcDataLayout::isStorable(nested));
  EXPECT_FALSE(dl.getTypeLayout(nested));
  EXPECT_FALSE(dl.getStateLayout(nested));
}

TEST_F(ArcDataLayoutTest, Arrays) {
  ArcDataLayout dl(module.get());
  auto array = hw::ArrayType::get(intType(9), 5);
  EXPECT_TRUE(ArcDataLayout::isStorable(array));
  EXPECT_EQ(dl.getTypeLayout(array), (TypeLayout{10, 2}));
  EXPECT_EQ(dl.getArrayStride(array), 2u);
  EXPECT_EQ(dl.getFieldOffset(array, 0), 0u);
  EXPECT_EQ(dl.getFieldOffset(array, 4), 8u);
  EXPECT_FALSE(dl.getFieldOffset(array, 5));

}

TEST_F(ArcDataLayoutTest, Structs) {
  ArcDataLayout dl(module.get());
  // Fields are laid out in declaration order.
  auto type = structType({intType(8), intType(32), intType(16)});
  EXPECT_EQ(dl.getTypeLayout(type), (TypeLayout{12, 4}));
  EXPECT_EQ(dl.getFieldOffset(type, 0), 0u);
  EXPECT_EQ(dl.getFieldOffset(type, 1), 4u);
  EXPECT_EQ(dl.getFieldOffset(type, 2), 8u);
  EXPECT_FALSE(dl.getFieldOffset(type, 3));

  // Nested aggregates.
  auto nested = structType({intType(1), hw::ArrayType::get(type, 2)});
  EXPECT_EQ(dl.getTypeLayout(nested), (TypeLayout{28, 4}));
  EXPECT_EQ(dl.getFieldOffset(nested, 1), 4u);

  // Empty structs occupy no memory.
  EXPECT_EQ(dl.getTypeLayout(structType({})), (TypeLayout{0, 1}));
}

TEST_F(ArcDataLayoutTest, LegacyLayout) {
  ArcDataLayout dl(module.get());
  // HWToLLVM reverses struct fields. This changes the field offsets, but not
  // the overall size and alignment.
  auto type = structType({intType(8), intType(32), intType(16)});
  EXPECT_EQ(dl.getLegacyLLVMTypeLayout(type), (TypeLayout{12, 4}));

  // HWToLLVM lowers unions to byte arrays, which have a lower alignment. A
  // state slot must be large and aligned enough for both layouts.
  auto nested = structType(
      {intType(8), unionType({intType(16), intType(64)}), intType(8)});
  auto layout = dl.getTypeLayout(nested);
  auto legacyLayout = dl.getLegacyLLVMTypeLayout(nested);
  auto stateLayout = dl.getStateLayout(nested);
  ASSERT_TRUE(layout && legacyLayout && stateLayout);
  EXPECT_EQ(*layout, (TypeLayout{24, 8}));
  EXPECT_EQ(*legacyLayout, (TypeLayout{10, 1}));
  EXPECT_EQ(*stateLayout, (TypeLayout{24, 8}));
}

TEST_F(ArcDataLayoutTest, Unions) {
  ArcDataLayout dl(module.get());
  auto inner = structType({intType(1), intType(1)});
  auto type = unionType({intType(32), inner, intType(1)});
  EXPECT_TRUE(ArcDataLayout::isStorable(type));
  EXPECT_EQ(dl.getTypeLayout(type), (TypeLayout{4, 4}));
  EXPECT_EQ(dl.getLegacyLLVMTypeLayout(type), (TypeLayout{4, 1}));
  EXPECT_EQ(dl.getStateLayout(type), (TypeLayout{4, 4}));
}

TEST_F(ArcDataLayoutTest, Memories) {
  ArcDataLayout dl(module.get());
  auto memType = [&](unsigned width) {
    return MemoryType::get(&context, 4, intType(width), intType(2));
  };
  EXPECT_EQ(dl.getMemoryStride(memType(1)), 1u);
  EXPECT_EQ(dl.getMemoryStride(memType(24)), 4u);
  EXPECT_EQ(dl.getMemoryStride(memType(48)), 8u);
  EXPECT_EQ(dl.getMemoryStride(memType(65)), 16u);
}

} // namespace

TEST_F(ArcDataLayoutTest, Variants) {
  ArcDataLayout dl(module.get());
  auto variantType = [&](ArrayRef<Type> types) {
    SmallVector<sim::VariantType::Alternative> alternatives;
    for (auto [index, type] : llvm::enumerate(types))
      alternatives.push_back(
          {StringAttr::get(&context, "a" + Twine(index)), type});
    return sim::VariantType::get(&context, alternatives);
  };

  // The tag is followed by the payload, aligned to the largest alternative.
  auto type = variantType({intType(8), intType(32), structType({intType(16)})});
  EXPECT_TRUE(ArcDataLayout::isStorable(type));
  EXPECT_EQ(ArcDataLayout::getVariantTagType(type), intType(8));
  EXPECT_EQ(dl.getTypeLayout(type), (TypeLayout{8, 4}));
  EXPECT_EQ(dl.getFieldOffset(type, 0), 4u);
  EXPECT_EQ(dl.getFieldOffset(type, 2), 4u);
  EXPECT_FALSE(dl.getFieldOffset(type, 3));
  EXPECT_EQ(dl.getStateLayout(type), (TypeLayout{8, 4}));

  // Small payloads are packed right after the tag.
  auto small = variantType({intType(8), intType(1)});
  EXPECT_EQ(dl.getTypeLayout(small), (TypeLayout{2, 1}));
  EXPECT_EQ(dl.getFieldOffset(small, 1), 1u);

  // A variant without alternatives only holds its tag.
  EXPECT_EQ(dl.getTypeLayout(variantType({})), (TypeLayout{1, 1}));

  // The tag grows with the number of alternatives, counting the valueless
  // state.
  SmallVector<Type> many(255, intType(8));
  EXPECT_EQ(ArcDataLayout::getVariantTagType(variantType(many)), intType(8));
  many.push_back(intType(8));
  EXPECT_EQ(ArcDataLayout::getVariantTagType(variantType(many)), intType(16));
  EXPECT_EQ(dl.getTypeLayout(variantType(many)), (TypeLayout{4, 2}));
}

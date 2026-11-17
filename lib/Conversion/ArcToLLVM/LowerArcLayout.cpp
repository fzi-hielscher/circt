//===- LowerArcLayout.cpp - Map Arc references to memory ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass maps the abstract types of references, memories, and buffers onto
// concrete memory offsets according to the Arc data layout. It is the only
// place in the pipeline that queries the data layout: all address computations
// and memory accesses that depend on the layout are lowered to LLVM operations
// on byte pointers. Remaining references are plain pointers that the Arc to
// LLVM lowering converts without knowledge of the layout.
//
//===----------------------------------------------------------------------===//

#include "circt/Conversion/ArcToLLVM.h"
#include "circt/Conversion/HWToLLVM.h"
#include "circt/Dialect/Arc/ArcDataLayout.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcTypes.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

namespace circt {
#define GEN_PASS_DEF_LOWERARCLAYOUT
#include "circt/Conversion/Passes.h.inc"
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;

/// Wrap a value produced by the lowering in a cast back to the original type of
/// the replaced op's result.
static Value castToOriginalType(OpBuilder &builder, Location loc, Value value,
                                Type type) {
  if (value.getType() == type)
    return value;
  return UnrealizedConversionCastOp::create(builder, loc, type, value)
      .getResult(0);
}

namespace {

/// A conversion pattern with access to the data layout of Arc's state and
/// buffers.
template <typename SourceOp>
struct ArcLayoutPattern : public OpConversionPattern<SourceOp> {
  ArcLayoutPattern(const TypeConverter &typeConverter, MLIRContext *context,
                   ArcDataLayout &dataLayout)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        dataLayout(dataLayout) {}

  /// Return the size of `type` in bytes. The type must be storable.
  uint64_t getTypeSize(Type type) const {
    auto size = dataLayout.getTypeSize(type);
    assert(size && "type should be storable");
    return *size;
  }

  /// Return the alignment of `type` in bytes. The type must be storable.
  uint64_t getTypeAlignment(Type type) const {
    auto alignment = dataLayout.getTypeAlignment(type);
    assert(alignment && "type should be storable");
    return *alignment;
  }

  /// Return the stride between array elements in bytes.
  uint64_t getArrayStride(Type type) const {
    auto stride = dataLayout.getArrayStride(type);
    assert(stride && "type should be a storable array");
    return *stride;
  }

  ArcDataLayout &dataLayout;
};

/// Compute a pointer `offset` bytes past `ptr`.
static Value createByteOffset(OpBuilder &builder, Location loc, Value ptr,
                              LLVM::GEPArg offset) {
  return LLVM::GEPOp::create(builder, loc,
                             LLVM::LLVMPointerType::get(builder.getContext()),
                             builder.getI8Type(), ptr, offset);
}

struct MemoryAccess {
  Value ptr;
  Value withinBounds;
};

static MemoryAccess prepareMemoryAccess(Location loc, Value memory,
                                        Value address, MemoryType type,
                                        uint64_t stride,
                                        ConversionPatternRewriter &rewriter) {
  auto zextAddrType = rewriter.getIntegerType(
      cast<IntegerType>(address.getType()).getWidth() + 1);
  Value addr = LLVM::ZExtOp::create(rewriter, loc, zextAddrType, address);
  Value addrLimit = LLVM::ConstantOp::create(
      rewriter, loc, zextAddrType,
      rewriter.getIntegerAttr(zextAddrType, type.getNumWords()));
  Value withinBounds = LLVM::ICmpOp::create(
      rewriter, loc, LLVM::ICmpPredicate::ult, addr, addrLimit);
  Value ptr = LLVM::GEPOp::create(
      rewriter, loc, LLVM::LLVMPointerType::get(memory.getContext()),
      LLVM::LLVMArrayType::get(rewriter.getI8Type(), stride), memory,
      ValueRange{addr});
  return {ptr, withinBounds};
}

struct MemoryReadOpLowering : public ArcLayoutPattern<arc::MemoryReadOp> {
  using ArcLayoutPattern::ArcLayoutPattern;
  LogicalResult
  matchAndRewrite(arc::MemoryReadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = typeConverter->convertType(op.getType());
    auto memoryType = cast<MemoryType>(op.getMemory().getType());
    auto stride = dataLayout.getMemoryStride(memoryType);
    assert(stride && "memory words should be storable");
    auto access = prepareMemoryAccess(op.getLoc(), adaptor.getMemory(),
                                      adaptor.getAddress(), memoryType, *stride,
                                      rewriter);

    // Only attempt to read the memory if the address is within bounds,
    // otherwise produce a zero value.
    rewriter.replaceOpWithNewOp<scf::IfOp>(
        op, access.withinBounds,
        [&](auto &builder, auto loc) {
          Value loadOp = LLVM::LoadOp::create(
              builder, loc, memoryType.getWordType(), access.ptr);
          scf::YieldOp::create(builder, loc, loadOp);
        },
        [&](auto &builder, auto loc) {
          Value zeroValue = LLVM::ConstantOp::create(
              builder, loc, type, builder.getIntegerAttr(type, 0));
          scf::YieldOp::create(builder, loc, zeroValue);
        });
    return success();
  }
};

struct MemoryWriteOpLowering : public ArcLayoutPattern<arc::MemoryWriteOp> {
  using ArcLayoutPattern::ArcLayoutPattern;
  LogicalResult
  matchAndRewrite(arc::MemoryWriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto memoryType = cast<MemoryType>(op.getMemory().getType());
    auto stride = dataLayout.getMemoryStride(memoryType);
    assert(stride && "memory words should be storable");
    auto access = prepareMemoryAccess(op.getLoc(), adaptor.getMemory(),
                                      adaptor.getAddress(), memoryType, *stride,
                                      rewriter);
    auto enable = access.withinBounds;

    // Only attempt to write the memory if the address is within bounds.
    rewriter.replaceOpWithNewOp<scf::IfOp>(
        op, enable, [&](auto &builder, auto loc) {
          LLVM::StoreOp::create(builder, loc, adaptor.getData(), access.ptr);
          scf::YieldOp::create(builder, loc);
        });
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Reference Patterns
//===----------------------------------------------------------------------===//

/// Load a value of the HW type `type` from memory. Aggregates are loaded leaf
/// by leaf at the offsets determined by the Arc data layout. This keeps memory
/// independent of the layout LLVM would pick for the HWToLLVM types.
static Value loadValue(OpBuilder &builder, Location loc, Value ptr, Type type,
                       const TypeConverter &typeConverter,
                       ArcDataLayout &dataLayout) {
  Type llvmType = typeConverter.convertType(type);

  if (auto structType = dyn_cast<hw::StructType>(type)) {
    Value result = LLVM::PoisonOp::create(builder, loc, llvmType);
    for (auto [index, field] : llvm::enumerate(structType.getElements())) {
      auto offset = dataLayout.getFieldOffset(type, index);
      Value fieldPtr = createByteOffset(builder, loc, ptr, int32_t(*offset));
      Value fieldValue = loadValue(builder, loc, fieldPtr, field.type,
                                   typeConverter, dataLayout);
      result = LLVM::InsertValueOp::create(
          builder, loc, result, fieldValue,
          HWToLLVMEndianessConverter::convertToLLVMEndianess(type, index));
    }
    return result;
  }

  if (auto arrayType = dyn_cast<hw::ArrayType>(type)) {
    Value result = LLVM::PoisonOp::create(builder, loc, llvmType);
    for (unsigned index = 0; index < arrayType.getNumElements(); ++index) {
      auto offset = dataLayout.getFieldOffset(type, index);
      Value elementPtr = createByteOffset(builder, loc, ptr, int32_t(*offset));
      Value element =
          loadValue(builder, loc, elementPtr, arrayType.getElementType(),
                    typeConverter, dataLayout);
      result =
          LLVM::InsertValueOp::create(builder, loc, result, element, index);
    }
    return result;
  }

  // Unions are opaque byte arrays in the HWToLLVM lowering.
  if (isa<hw::UnionType>(type))
    return LLVM::LoadOp::create(builder, loc, llvmType, ptr, /*alignment=*/1);

  return LLVM::LoadOp::create(builder, loc, llvmType, ptr,
                              *dataLayout.getTypeAlignment(type));
}

/// Store a value of the HW type `type` to memory. This is the counterpart to
/// `loadValue`.
static void storeValue(OpBuilder &builder, Location loc, Value value, Value ptr,
                       Type type, ArcDataLayout &dataLayout) {
  if (auto structType = dyn_cast<hw::StructType>(type)) {
    for (auto [index, field] : llvm::enumerate(structType.getElements())) {
      auto offset = dataLayout.getFieldOffset(type, index);
      Value fieldPtr = createByteOffset(builder, loc, ptr, int32_t(*offset));
      Value fieldValue = LLVM::ExtractValueOp::create(
          builder, loc, value,
          HWToLLVMEndianessConverter::convertToLLVMEndianess(type, index));
      storeValue(builder, loc, fieldValue, fieldPtr, field.type, dataLayout);
    }
    return;
  }

  if (auto arrayType = dyn_cast<hw::ArrayType>(type)) {
    for (unsigned index = 0; index < arrayType.getNumElements(); ++index) {
      auto offset = dataLayout.getFieldOffset(type, index);
      Value elementPtr = createByteOffset(builder, loc, ptr, int32_t(*offset));
      Value element = LLVM::ExtractValueOp::create(builder, loc, value, index);
      storeValue(builder, loc, element, elementPtr, arrayType.getElementType(),
                 dataLayout);
    }
    return;
  }

  // Unions are opaque byte arrays in the HWToLLVM lowering.
  if (isa<hw::UnionType>(type)) {
    LLVM::StoreOp::create(builder, loc, value, ptr, /*alignment=*/1);
    return;
  }

  LLVM::StoreOp::create(builder, loc, value, ptr,
                        *dataLayout.getTypeAlignment(type));
}

/// Write the constant `attr` of the HW type `type` into `bytes` at offset
/// `base`, according to the Arc data layout. Uses the same attribute format as
/// `hw.aggregate_constant`. This is hardcoded for little endian targets.
static LogicalResult packConstant(Attribute attr, Type type,
                                  ArcDataLayout &dataLayout,
                                  MutableArrayRef<uint8_t> bytes,
                                  uint64_t base) {
  if (auto structType = dyn_cast<hw::StructType>(type)) {
    auto fields = cast<ArrayAttr>(attr);
    for (auto [index, field] : llvm::enumerate(structType.getElements()))
      if (failed(packConstant(fields[index], field.type, dataLayout, bytes,
                              base + *dataLayout.getFieldOffset(type, index))))
        return failure();
    return success();
  }

  if (auto arrayType = dyn_cast<hw::ArrayType>(type)) {
    // Array constants list their elements from the highest to the lowest
    // index.
    auto elements = cast<ArrayAttr>(attr);
    unsigned numElements = arrayType.getNumElements();
    for (unsigned index = 0; index < numElements; ++index)
      if (failed(packConstant(elements[numElements - index - 1],
                              arrayType.getElementType(), dataLayout, bytes,
                              base + *dataLayout.getFieldOffset(type, index))))
        return failure();
    return success();
  }

  auto intAttr = dyn_cast<IntegerAttr>(attr);
  if (!intAttr || !isa<IntegerType>(type))
    return failure();
  const APInt &value = intAttr.getValue();
  unsigned width = value.getBitWidth();
  for (unsigned i = 0; i * 8 < width; ++i)
    bytes[base + i] =
        value.extractBitsAsZExtValue(std::min(8u, width - i * 8), i * 8);
  return success();
}

/// Return the HW array type referenced by an array reference.
static hw::ArrayType getArrayType(Type type) {
  return cast<hw::ArrayType>(cast<RefType>(type).getType());
}

struct RefAllocOpLowering : public ArcLayoutPattern<RefAllocOp> {
  using ArcLayoutPattern::ArcLayoutPattern;

  LogicalResult
  matchAndRewrite(RefAllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = op.getType().getType();
    auto size = LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI64Type(), getTypeSize(type));
    rewriter.replaceOpWithNewOp<LLVM::AllocaOp>(
        op, LLVM::LLVMPointerType::get(getContext()), rewriter.getI8Type(),
        size, getTypeAlignment(type));
    return success();
  }
};

struct RefFromStateOpLowering : public OpConversionPattern<RefFromStateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(RefFromStateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getState());
    return success();
  }
};

struct RefArrayElementOpLowering : public ArcLayoutPattern<RefArrayElementOp> {
  using ArcLayoutPattern::ArcLayoutPattern;

  LogicalResult
  matchAndRewrite(RefArrayElementOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    hw::ArrayType arrayType = getArrayType(op.getInput().getType());
    auto i64Ty = rewriter.getI64Type();

    // Clamp the index to the last element to never access memory outside the
    // array.
    Value maxIndex = LLVM::ConstantOp::create(rewriter, loc, i64Ty,
                                              arrayType.getNumElements() - 1);
    Value index = LLVM::UMinOp::create(rewriter, loc, i64Ty, adaptor.getIndex(),
                                       maxIndex);
    Value stride = LLVM::ConstantOp::create(rewriter, loc, i64Ty,
                                            getArrayStride(arrayType));
    Value offset = LLVM::MulOp::create(rewriter, loc, index, stride);
    rewriter.replaceOp(
        op, createByteOffset(rewriter, loc, adaptor.getInput(), offset));
    return success();
  }
};

struct RefArraySliceOpLowering : public ArcLayoutPattern<RefArraySliceOp> {
  using ArcLayoutPattern::ArcLayoutPattern;

  LogicalResult
  matchAndRewrite(RefArraySliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    hw::ArrayType inputType = getArrayType(op.getInput().getType());
    hw::ArrayType resultType = getArrayType(op.getResult().getType());
    auto i64Ty = rewriter.getI64Type();

    // Clamp the low index such that the slice never extends beyond the end of
    // the input.
    Value maxLowIndex = LLVM::ConstantOp::create(
        rewriter, loc, i64Ty,
        inputType.getNumElements() - resultType.getNumElements());
    Value lowIndex = LLVM::UMinOp::create(rewriter, loc, i64Ty,
                                          adaptor.getLowIndex(), maxLowIndex);
    Value stride = LLVM::ConstantOp::create(rewriter, loc, i64Ty,
                                            getArrayStride(inputType));
    Value offset = LLVM::MulOp::create(rewriter, loc, lowIndex, stride);
    rewriter.replaceOp(
        op, createByteOffset(rewriter, loc, adaptor.getInput(), offset));
    return success();
  }
};

struct RefFieldOpLowering : public ArcLayoutPattern<RefFieldOp> {
  using ArcLayoutPattern::ArcLayoutPattern;

  LogicalResult
  matchAndRewrite(RefFieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto offset = dataLayout.getFieldOffset(op.getInput().getType().getType(),
                                            op.getFieldIndex());
    assert(offset && "struct should be storable");
    rewriter.replaceOp(op,
                       createByteOffset(rewriter, op.getLoc(),
                                        adaptor.getInput(), int32_t(*offset)));
    return success();
  }
};

/// Casting the kind of a reference does not change the referenced memory.
struct RefKindCastOpLowering : public OpConversionPattern<RefKindCastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(RefKindCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

struct RefLoadOpLowering : public ArcLayoutPattern<RefLoadOp> {
  using ArcLayoutPattern::ArcLayoutPattern;

  LogicalResult
  matchAndRewrite(RefLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value value = loadValue(rewriter, op.getLoc(), adaptor.getRef(),
                            op.getType(), *getTypeConverter(), dataLayout);
    rewriter.replaceOp(
        op, castToOriginalType(rewriter, op.getLoc(), value, op.getType()));
    return success();
  }
};

struct RefStoreOpLowering : public ArcLayoutPattern<RefStoreOp> {
  using ArcLayoutPattern::ArcLayoutPattern;

  LogicalResult
  matchAndRewrite(RefStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    storeValue(rewriter, op.getLoc(), adaptor.getValue(), adaptor.getRef(),
               op.getValue().getType(), dataLayout);
    rewriter.eraseOp(op);
    return success();
  }
};

struct RefCopyOpLowering : public ArcLayoutPattern<RefCopyOp> {
  using ArcLayoutPattern::ArcLayoutPattern;

  LogicalResult
  matchAndRewrite(RefCopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value size =
        LLVM::ConstantOp::create(rewriter, op.getLoc(), rewriter.getI64Type(),
                                 getTypeSize(op.getDest().getType().getType()));
    // Use a memmove rather than a memcpy since the references may alias.
    rewriter.replaceOpWithNewOp<LLVM::MemmoveOp>(
        op, adaptor.getDest(), adaptor.getSource(), size, /*isVolatile=*/false);
    return success();
  }
};

struct RefGlobalOpLowering : public ArcLayoutPattern<RefGlobalOp> {
  using ArcLayoutPattern::ArcLayoutPattern;

  LogicalResult
  matchAndRewrite(RefGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    uint64_t size = getTypeSize(op.getType());
    SmallVector<uint8_t> bytes(size, 0);
    if (failed(packConstant(op.getValue(), op.getType(), dataLayout, bytes, 0)))
      return rewriter.notifyMatchFailure(op, "unsupported constant");

    auto i8Ty = rewriter.getI8Type();
    SmallVector<APInt> byteValues;
    for (uint8_t byte : bytes)
      byteValues.emplace_back(8, byte);
    auto initializer = DenseElementsAttr::get(
        RankedTensorType::get({static_cast<int64_t>(size)}, i8Ty), byteValues);
    rewriter.replaceOpWithNewOp<LLVM::GlobalOp>(
        op, LLVM::LLVMArrayType::get(i8Ty, size), /*isConstant=*/true,
        LLVM::Linkage::Internal, op.getSymName(), initializer,
        getTypeAlignment(op.getType()));
    return success();
  }
};

struct RefGetGlobalOpLowering : public OpConversionPattern<RefGetGlobalOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(RefGetGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::AddressOfOp>(
        op, LLVM::LLVMPointerType::get(getContext()), op.getGlobalAttr());
    return success();
  }
};

/// Lowers casts from array references to LLVM arrays by loading the array.
struct RefToLLVMArrayOpLowering
    : public ArcLayoutPattern<UnrealizedConversionCastOp> {
  using ArcLayoutPattern::ArcLayoutPattern;

  LogicalResult
  matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto refType = dyn_cast<RefType>(op.getOperand(0).getType());
    if (!refType || !isa<LLVM::LLVMArrayType>(op.getResult(0).getType()))
      return failure();

    auto arrayType = getArrayType(refType);
    if (getTypeConverter()->convertType(arrayType) != op.getResult(0).getType())
      return rewriter.notifyMatchFailure(op, "result type mismatch");
    Value loaded = loadValue(rewriter, op.getLoc(), adaptor.getInputs().front(),
                             arrayType, *getTypeConverter(), dataLayout);
    rewriter.replaceOp(op, loaded);
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {
struct LowerArcLayoutPass
    : public circt::impl::LowerArcLayoutBase<LowerArcLayoutPass> {
  void runOnOperation() override;
};
} // namespace

void LowerArcLayoutPass::runOnOperation() {
  ArcDataLayout dataLayout(getOperation());

  // Add `dereferenceable(<N>)` attributes to all function arguments that take
  // references.
  Builder builder(&getContext());
  for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
    for (int i = 0, e = func.getNumArguments(); i != e; ++i) {
      if (auto refType = dyn_cast<RefType>(func.getArgumentTypes()[i])) {
        auto byteWidth = dataLayout.getTypeSize(refType.getType());
        if (!byteWidth)
          continue;
        func.setArgAttr(i, LLVM::LLVMDialect::getDereferenceableAttrName(),
                        builder.getI64IntegerAttr(*byteWidth));
      }
    }
  }

  // References, states, and memories become plain pointers. HW types map to
  // their LLVM counterparts, such that loaded aggregates can be assembled.
  // Every other type remains unchanged.
  DataLayout mlirDataLayout = DataLayout::closest(getOperation());
  LLVMTypeConverter converter(&getContext());
  converter.addConversion([](Type type) -> std::optional<Type> {
    if (isa<IndexType>(type))
      return std::nullopt;
    return type;
  });
  populateHWToLLVMTypeConversions(converter, mlirDataLayout);
  converter.addConversion([&](RefType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](StateType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](MemoryType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  auto materialize = [](OpBuilder &builder, Type type, ValueRange inputs,
                        Location loc) -> Value {
    if (inputs.size() != 1)
      return {};
    return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
        .getResult(0);
  };
  converter.addSourceMaterialization(materialize);
  converter.addTargetMaterialization(materialize);

  ConversionTarget target(getContext());
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
  target.addIllegalOp<MemoryReadOp, MemoryWriteOp, RefAllocOp,
                      RefArrayElementOp, RefArraySliceOp, RefCopyOp, RefFieldOp,
                      RefFromStateOp, RefGetGlobalOp, RefGlobalOp,
                      RefKindCastOp, RefLoadOp, RefStoreOp>();
  // Casts from array references to LLVM arrays load the array. These are
  // inserted by the InsertRuntime pass.
  target.addDynamicallyLegalOp<UnrealizedConversionCastOp>([](Operation *op) {
    return !(op->getNumOperands() == 1 && op->getNumResults() == 1 &&
             isa<RefType>(op->getOperand(0).getType()) &&
             isa<LLVM::LLVMArrayType>(op->getResult(0).getType()));
  });

  RewritePatternSet patterns(&getContext());
  patterns.add<RefFromStateOpLowering, RefGetGlobalOpLowering,
               RefKindCastOpLowering>(converter, &getContext());
  // clang-format off
  patterns.add<
    MemoryReadOpLowering,
    MemoryWriteOpLowering,
    RefAllocOpLowering,
    RefArrayElementOpLowering,
    RefArraySliceOpLowering,
    RefCopyOpLowering,
    RefFieldOpLowering,
    RefGlobalOpLowering,
    RefLoadOpLowering,
    RefStoreOpLowering,
    RefToLLVMArrayOpLowering
  >(converter, &getContext(), dataLayout);
  // clang-format on

  ConversionConfig config;
  config.allowPatternRollback = false;
  if (failed(applyPartialConversion(getOperation(), target, std::move(patterns),
                                    config)))
    signalPassFailure();
}

std::unique_ptr<OperationPass<ModuleOp>> circt::createLowerArcLayoutPass() {
  return std::make_unique<LowerArcLayoutPass>();
}

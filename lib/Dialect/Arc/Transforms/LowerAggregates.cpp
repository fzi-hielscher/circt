//===- LowerAggregates.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cassert>
#include <utility>

#include "circt/Dialect/Arc/ArcAttributes.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "circt/Dialect/Arc/ArcTypes.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Sim/SimOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

#define DEBUG_TYPE "arc-lower-aggregates"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_LOWERAGGREGATES
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;
using namespace hw;
using ::llvm::enumerate;

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

/// Return the number of elements of the array referenced by `type`.
static int getNumElements(Type type) {
  return cast<ArrayType>(cast<RefType>(type).getType()).getNumElements();
}

namespace {
struct LowerAggregatesPass
    : public arc::impl::LowerAggregatesBase<LowerAggregatesPass> {

  void runOnOperation() override;
};

Value asIndex(Value value, OpBuilder &builder) {
  Location loc = builder.getUnknownLoc();
  if (Operation *parent = value.getDefiningOp()) {
    loc = parent->getLoc();
  }
  return arith::IndexCastUIOp::create(builder, loc, builder.getIndexType(),
                                      value);
}

// Aggregate values are represented by `readonly` references. A value is
// produced by allocating a `local` buffer, filling it in, and finishing it with
// a cast to `readonly`. The buffer is never written again afterwards. Buffers
// written by other operations, such as sret buffers, remain `local`.

/// Allocate a new local buffer for a value of the type referenced by
/// `refType`.
static Value allocBuffer(Type refType, OpBuilder &builder, Location loc) {
  return RefAllocOp::create(
      builder, loc,
      RefType::get(cast<RefType>(refType).getType(), RefKind::Local));
}

/// Finish filling in a buffer and return it as an aggregate value.
static Value finishBuffer(Value buffer, OpBuilder &builder, Location loc) {
  auto refType = cast<RefType>(buffer.getType());
  return RefKindCastOp::create(builder, loc,
                               refType.withKind(RefKind::Readonly), buffer);
}

/// Allocate a new local buffer and copy the value referenced by `ref` into it.
static Value cloneRef(Value ref, OpBuilder &builder, Location loc) {
  Value alloc = allocBuffer(ref.getType(), builder, loc);
  RefCopyOp::create(builder, loc, alloc, ref);
  return alloc;
}

/// Write `value` to the memory referenced by `ref`. If the value has been
/// bufferized itself, it is copied from its buffer.
static void storeOrCopy(Value value, Value ref, OpBuilder &builder,
                        Location loc) {
  if (isa<RefType>(value.getType()))
    RefCopyOp::create(builder, loc, ref, value);
  else
    RefStoreOp::create(builder, loc, value, ref);
}

/// Return a condition that indicates whether `index` is a valid index into an
/// array of type `arrayType`, or null if all possible indices are valid.
static Value getIndexInBounds(OpBuilder &builder, Location loc,
                              ArrayType arrayType, Value index) {
  auto numElements = arrayType.getNumElements();
  auto indexWidth = cast<IntegerType>(index.getType()).getWidth();
  if (indexWidth < 64 && (uint64_t(1) << indexWidth) <= numElements)
    return {};
  auto limit =
      hw::ConstantOp::create(builder, loc, index.getType(), numElements);
  return comb::ICmpOp::create(builder, loc, comb::ICmpPredicate::ult, index,
                              limit);
}

/// Return whether a function result of type `type`, converted to `newType`, is
/// returned through a buffer allocated by the caller. This is the case for all
/// bufferized aggregates, but not for references returned by the function.
static bool isSRetResult(Type type, Type newType) {
  return !isa<RefType>(type) && isa<RefType>(newType);
}

/// Return a reference to the field `index` of the struct referenced by `ref`,
/// or to the payload of alternative `index` of the referenced variant.
static Value getFieldRef(Value ref, unsigned index, OpBuilder &builder,
                         Location loc) {
  auto type = cast<RefType>(ref.getType()).getType();
  if (auto variantType = dyn_cast<sim::VariantType>(type))
    return RefFieldOp::create(builder, loc, ref,
                              variantType.getAlternatives()[index].name);
  auto structType = cast<StructType>(type);
  return RefFieldOp::create(builder, loc, ref,
                            structType.getElements()[index].name);
}

/// Converts the signature of a function. Every array result is removed and
/// replaced by a leading argument marked with `arc.sret`, holding a buffer
/// allocated by the caller that the function writes the result to.
struct ConvertFunc : public OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    TypeConverter::SignatureConversion conversion(op.getNumArguments());

    auto emptyAttrs = rewriter.getDictionaryAttr({});
    auto sretAttrs = rewriter.getDictionaryAttr(
        rewriter.getNamedAttr(kSRetAttrName, rewriter.getUnitAttr()));
    SmallVector<Type> newArgTypes;
    SmallVector<Attribute> newArgAttrs;
    SmallVector<Type> newResultTypes;
    SmallVector<Attribute> newResultAttrs;

    for (auto [index, type] : llvm::enumerate(op.getResultTypes())) {
      Type newType = converter.convertType(type);
      if (!newType)
        return failure();
      auto attrs = op.getResultAttrDict(index);
      if (isSRetResult(type, newType)) {
        // The function writes to the sret buffer.
        newType = cast<RefType>(newType).withKind(RefKind::Local);
        conversion.addInputs(newType);
        newArgTypes.push_back(newType);
        newArgAttrs.push_back(sretAttrs);
      } else {
        newResultTypes.push_back(newType);
        newResultAttrs.push_back(attrs ? attrs : emptyAttrs);
      }
    }
    for (auto [index, type] : llvm::enumerate(op.getArgumentTypes())) {
      Type newType = converter.convertType(type);
      if (!newType)
        return failure();
      auto attrs = op.getArgAttrDict(index);
      newArgTypes.push_back(newType);
      newArgAttrs.push_back(attrs ? attrs : emptyAttrs);
    }

    if (failed(converter.convertSignatureArgs(op.getArgumentTypes(),
                                              conversion)) ||
        failed(rewriter.convertRegionTypes(&op.getBody(), converter,
                                           &conversion))) {
      return failure();
    }

    rewriter.modifyOpInPlace(op, [&] {
      op.setType(FunctionType::get(getContext(), newArgTypes, newResultTypes));
      op.setAllArgAttrs(newArgAttrs);
      op.setAllResultAttrs(newResultAttrs);
    });

    return success();
  }
};

/// Copies every returned array into its sret buffer and removes it from the
/// returned values.
struct ConvertReturn : public OpConversionPattern<func::ReturnOp> {
  ConvertReturn(const TypeConverter &typeConverter, MLIRContext *context,
                const DenseMap<Operation *, FunctionType> &originalTypes)
      : OpConversionPattern(typeConverter, context),
        originalTypes(originalTypes) {}

  LogicalResult
  matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The uses of the original operands may already have been replaced, so the
    // operands that are returned through sret buffers are identified based on
    // the function's original signature.
    auto func = op->getParentOfType<func::FuncOp>();
    auto originalResultTypes = originalTypes.at(func).getResults();
    unsigned sretIndex = 0;
    SmallVector<Value> newOperands;
    for (auto [type, operand] :
         llvm::zip_equal(originalResultTypes, adaptor.getOperands())) {
      if (isSRetResult(type, getTypeConverter()->convertType(type))) {
        Value arg = func.getArgument(sretIndex++);
        assert(func.getArgAttr(cast<BlockArgument>(arg).getArgNumber(),
                               kSRetAttrName));
        RefCopyOp::create(rewriter, op.getLoc(), arg, operand);
      } else {
        newOperands.push_back(operand);
      }
    }
    rewriter.modifyOpInPlace(op, [&] { op->setOperands(newOperands); });
    return success();
  }

  const DenseMap<Operation *, FunctionType> &originalTypes;
};

/// Allocates a buffer for every array result of a call and passes it to the
/// callee. The buffers replace the array results of the call.
struct ConvertCall : public OpConversionPattern<func::CallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> newOperands;
    SmallVector<Type> newResultTypes;
    SmallVector<Value> replacements;
    for (Type type : op.getResultTypes()) {
      Type newType = getTypeConverter()->convertType(type);
      if (!newType)
        return failure();
      if (isSRetResult(type, newType)) {
        Value alloc = allocBuffer(newType, rewriter, op.getLoc());
        newOperands.push_back(alloc);
        replacements.push_back(alloc);
      } else {
        newResultTypes.push_back(newType);
        replacements.push_back({});
      }
    }
    llvm::append_range(newOperands, adaptor.getOperands());

    auto newCall = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                        newResultTypes, newOperands);
    newCall->setDiscardableAttrs(op->getDiscardableAttrDictionary());

    // The buffers written by the callee become the aggregate results.
    auto newResults = newCall.getResults().begin();
    for (auto &replacement : replacements)
      replacement = replacement
                        ? finishBuffer(replacement, rewriter, op.getLoc())
                        : *newResults++;
    rewriter.replaceOp(op, replacements);
    return success();
  }
};

/// Lowers `hw.aggregate_constant` to a reference to a constant global. Globals
/// are shared among all identical constants.
struct ConvertAggregateConstant
    : public OpConversionPattern<AggregateConstantOp> {
  using GlobalKey = std::pair<Type, Attribute>;

  ConvertAggregateConstant(const TypeConverter &typeConverter,
                           MLIRContext *context, SymbolTable &symbolTable,
                           DenseMap<GlobalKey, RefGlobalOp> &globals)
      : OpConversionPattern(typeConverter, context), symbolTable(symbolTable),
        globals(globals) {}

  LogicalResult
  matchAndRewrite(AggregateConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newType = cast<RefType>(getTypeConverter()->convertType(op.getType()));
    auto &global = globals[{op.getType(), op.getFieldsAttr()}];
    if (!global) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(
          &symbolTable.getOp()->getRegion(0).front());
      global = RefGlobalOp::create(rewriter, op.getLoc(),
                                   rewriter.getStringAttr("_arc_constant"),
                                   op.getType(), op.getFieldsAttr());
      symbolTable.insert(global);
    }
    // Borrow the constant. Aggregate values are never modified, so no copy is
    // needed.
    rewriter.replaceOpWithNewOp<RefGetGlobalOp>(op, newType,
                                                global.getSymNameAttr());
    return success();
  }

  SymbolTable &symbolTable;
  DenseMap<GlobalKey, RefGlobalOp> &globals;
};

/// Lowers `hw.array_get` to an element view. Leaf elements are loaded, and
/// aggregate elements are accessed in place, since the input array is never
/// modified. Out-of-bounds reads produce zero.
struct ConvertArrayGet : public OpConversionPattern<ArrayGetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::ArrayGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Value inBounds =
        getIndexInBounds(rewriter, loc, op.getInput().getType(), op.getIndex());

    // Leaf elements are loaded unconditionally, which avoids a branch. Since
    // loading through an out-of-bounds reference is undefined, an
    // out-of-bounds index is replaced with zero, and the loaded value is
    // replaced with zero afterwards.
    if (!isa<RefType>(getTypeConverter()->convertType(op.getType()))) {
      Value index = op.getIndex();
      if (inBounds) {
        Value zero = hw::ConstantOp::create(rewriter, loc, index.getType(), 0);
        index = comb::MuxOp::create(rewriter, loc, inBounds, index, zero);
      }
      Value element = RefArrayElementOp::create(
          rewriter, loc, adaptor.getInput(), asIndex(index, rewriter));
      Value value = RefLoadOp::create(rewriter, loc, element);
      if (inBounds) {
        Value zero = hw::ConstantOp::create(rewriter, loc, value.getType(), 0);
        value = comb::MuxOp::create(rewriter, loc, inBounds, value, zero);
      }
      rewriter.replaceOp(op, value);
      return success();
    }

    // Aggregate elements are used in place if the index is always in bounds.
    // Otherwise the element is copied into a buffer that is zeroed if the
    // index is out of bounds. The element is only accessed if it is in bounds.
    Value element = RefArrayElementOp::create(rewriter, loc, adaptor.getInput(),
                                              asIndex(op.getIndex(), rewriter));
    if (!inBounds) {
      rewriter.replaceOp(op, element);
      return success();
    }
    auto buffer = allocBuffer(element.getType(), rewriter, loc);
    auto ifOp = scf::IfOp::create(rewriter, loc, inBounds, true);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(ifOp.thenYield());
      RefCopyOp::create(rewriter, loc, buffer, element);
      rewriter.setInsertionPoint(ifOp.elseYield());
      RefZeroOp::create(rewriter, loc, buffer);
    }
    rewriter.replaceOp(op, finishBuffer(buffer, rewriter, loc));
    return success();
  }
};

/// Lowers `hw.array_inject` to a copy of the input array with one element
/// overwritten. Out-of-bounds writes are dropped.
struct ConvertArrayInject : public OpConversionPattern<ArrayInjectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayInjectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Copy the input array before modifying it, since it may still be used.
    auto loc = op.getLoc();
    Value dest = cloneRef(adaptor.getInput(), rewriter, loc);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      if (auto inBounds = getIndexInBounds(
              rewriter, loc, op.getInput().getType(), op.getIndex())) {
        auto ifOp = scf::IfOp::create(rewriter, loc, inBounds, false);
        rewriter.setInsertionPoint(ifOp.thenYield());
      }
      Value index = asIndex(op.getIndex(), rewriter);
      Value element = RefArrayElementOp::create(rewriter, loc, dest, index);
      storeOrCopy(adaptor.getElement(), element, rewriter, loc);
    }
    rewriter.replaceOp(op, finishBuffer(dest, rewriter, loc));
    return success();
  }
};

struct ConvertArraySlice : public OpConversionPattern<ArraySliceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArraySliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Because we're converting from value semantics we can assume that the
    // input buffer is immutable, so we don't need to copy it.
    //
    // A slice extending beyond the end of the input is undefined in HW, but
    // accessing an out-of-bounds reference would be undefined behavior in the
    // simulation. Clamp the low index such that the slice stays within the
    // input, unless the index cannot exceed that bound anyway.
    auto loc = op.getLoc();
    Value lowIndex = op.getLowIndex();
    ArrayType inputType = op.getInput().getType();
    ArrayType resultType = op.getType();
    uint64_t maxLowIndex =
        inputType.getNumElements() - resultType.getNumElements();
    auto indexWidth = cast<IntegerType>(lowIndex.getType()).getWidth();
    if (indexWidth >= 64 || (uint64_t(1) << indexWidth) - 1 > maxLowIndex) {
      Value max = hw::ConstantOp::create(rewriter, loc, lowIndex.getType(),
                                         maxLowIndex);
      Value inBounds = comb::ICmpOp::create(
          rewriter, loc, comb::ICmpPredicate::ule, lowIndex, max);
      lowIndex = comb::MuxOp::create(rewriter, loc, inBounds, lowIndex, max);
    }
    Value index = asIndex(lowIndex, rewriter);
    Type destType = getTypeConverter()->convertType(op.getType());
    rewriter.replaceOpWithNewOp<RefArraySliceOp>(op, destType,
                                                 adaptor.getInput(), index);
    return success();
  }
};

struct ConvertArrayConcat : public OpConversionPattern<ArrayConcatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayConcatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type destType = getTypeConverter()->convertType(op.getType());
    Value dest = allocBuffer(destType, rewriter, op.getLoc());

    // ArrayConcatOp's operands are ordered from most significant to least
    // significant.
    int offset = getNumElements(destType);
    for (Value operand : adaptor.getOperands()) {
      offset -= getNumElements(operand.getType());
      Value index =
          arith::ConstantIndexOp::create(rewriter, op.getLoc(), offset);
      auto sliceType =
          cast<RefType>(operand.getType()).withKind(RefKind::Local);
      Value destSlice = RefArraySliceOp::create(rewriter, op.getLoc(),
                                                sliceType, dest, index);
      RefCopyOp::create(rewriter, op.getLoc(), destSlice, operand);
    }
    assert(offset == 0);
    rewriter.replaceOp(op, finishBuffer(dest, rewriter, op.getLoc()));
    return success();
  }
};

struct ConvertArrayCreate : public OpConversionPattern<ArrayCreateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = getTypeConverter()->convertType(op.getType());
    Value alloc = allocBuffer(newType, rewriter, op.getLoc());
    // ArrayCreateOp's operands are ordered from most significant to least
    // significant.
    auto inputs = adaptor.getInputs();
    for (auto [i, input] : llvm::enumerate(inputs)) {
      Value index = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                   inputs.size() - i - 1);
      Value element =
          RefArrayElementOp::create(rewriter, op.getLoc(), alloc, index);
      storeOrCopy(input, element, rewriter, op.getLoc());
    }
    rewriter.replaceOp(op, finishBuffer(alloc, rewriter, op.getLoc()));
    return success();
  }
};

struct ConvertStructCreate : public OpConversionPattern<StructCreateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(StructCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = getTypeConverter()->convertType(op.getType());
    Value alloc = allocBuffer(newType, rewriter, op.getLoc());
    for (auto [index, input] : llvm::enumerate(adaptor.getInput())) {
      Value field = getFieldRef(alloc, index, rewriter, op.getLoc());
      storeOrCopy(input, field, rewriter, op.getLoc());
    }
    rewriter.replaceOp(op, finishBuffer(alloc, rewriter, op.getLoc()));
    return success();
  }
};

/// Read a field of a bufferized struct. Aggregate fields are accessed in place,
/// since the struct is never modified.
static Value extractField(Value input, unsigned index, Type fieldType,
                          const TypeConverter &converter, OpBuilder &builder,
                          Location loc) {
  Value field = getFieldRef(input, index, builder, loc);
  if (isa<RefType>(converter.convertType(fieldType)))
    return field;
  return RefLoadOp::create(builder, loc, field);
}

struct ConvertStructExtract : public OpConversionPattern<StructExtractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(StructExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, extractField(adaptor.getInput(), op.getFieldIndex(),
                                        op.getType(), *getTypeConverter(),
                                        rewriter, op.getLoc()));
    return success();
  }
};

struct ConvertStructExplode : public OpConversionPattern<StructExplodeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(StructExplodeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> fields;
    for (auto [index, result] : llvm::enumerate(op.getResults()))
      fields.push_back(extractField(adaptor.getInput(), index, result.getType(),
                                    *getTypeConverter(), rewriter,
                                    op.getLoc()));
    rewriter.replaceOp(op, fields);
    return success();
  }
};

struct ConvertStructInject : public OpConversionPattern<StructInjectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(StructInjectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Copy the input struct before modifying it, since it may still be used.
    Value dest = cloneRef(adaptor.getInput(), rewriter, op.getLoc());
    Value field = getFieldRef(dest, op.getFieldIndex(), rewriter, op.getLoc());
    storeOrCopy(adaptor.getNewValue(), field, rewriter, op.getLoc());
    rewriter.replaceOp(op, finishBuffer(dest, rewriter, op.getLoc()));
    return success();
  }
};

/// The original result types of `arc.execute` ops converted by
/// `ConvertExecute`, used to identify the outputs returned through buffers.
using ExecuteResultTypes = DenseMap<Operation *, SmallVector<Type>>;

/// Lowers `arc.execute` ops with aggregate operands or results. Like function
/// results, aggregate results are written to buffers allocated outside the op,
/// which are passed as additional trailing operands. The aggregate results are
/// removed, and the buffers are used in their place. Since the op is isolated
/// from above, this is the only way to return a buffer that outlives the body.
struct ConvertExecute : public OpConversionPattern<ExecuteOp> {
  ConvertExecute(const TypeConverter &typeConverter, MLIRContext *context,
                 ExecuteResultTypes &originalTypes)
      : OpConversionPattern(typeConverter, context),
        originalTypes(originalTypes) {}

  LogicalResult
  matchAndRewrite(ExecuteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    SmallVector<Value> inputs(adaptor.getInputs());
    SmallVector<Type> newResultTypes;
    SmallVector<Value> buffers;
    for (Type type : op.getResultTypes()) {
      Type newType = converter.convertType(type);
      if (!newType)
        return failure();
      if (isSRetResult(type, newType)) {
        Value buffer = allocBuffer(newType, rewriter, op.getLoc());
        buffers.push_back(buffer);
        inputs.push_back(buffer);
      } else {
        newResultTypes.push_back(newType);
        buffers.push_back({});
      }
    }

    // Convert the entry block arguments and add arguments for the buffers.
    TypeConverter::SignatureConversion conversion(op.getInputs().size());
    for (auto [index, input] : llvm::enumerate(adaptor.getInputs()))
      conversion.addInputs(index, input.getType());
    for (auto input : ArrayRef(inputs).drop_front(op.getInputs().size()))
      conversion.addInputs(input.getType());

    auto newOp =
        ExecuteOp::create(rewriter, op.getLoc(), newResultTypes, inputs);
    originalTypes[newOp] = SmallVector<Type>(op.getResultTypes());
    rewriter.inlineRegionBefore(op.getBody(), newOp.getBody(),
                                newOp.getBody().end());
    if (failed(rewriter.convertRegionTypes(&newOp.getBody(), converter,
                                           &conversion)))
      return failure();

    // The buffers written by the body become the aggregate results.
    SmallVector<Value> replacements;
    auto newResults = newOp.getResults().begin();
    for (Value buffer : buffers)
      replacements.push_back(
          buffer ? finishBuffer(buffer, rewriter, op.getLoc()) : *newResults++);
    rewriter.replaceOp(op, replacements);
    return success();
  }

  ExecuteResultTypes &originalTypes;
};

/// Lowers the `arc.output` terminators of `arc.execute` ops. Aggregate results
/// are copied into the buffers passed in as trailing operands of the op, and
/// removed from the outputs.
struct ConvertExecuteOutput : public OpConversionPattern<arc::OutputOp> {
  ConvertExecuteOutput(const TypeConverter &typeConverter, MLIRContext *context,
                       ExecuteResultTypes &originalTypes)
      : OpConversionPattern(typeConverter, context),
        originalTypes(originalTypes) {}

  LogicalResult
  matchAndRewrite(arc::OutputOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto executeOp = dyn_cast<ExecuteOp>(op->getParentOp());
    if (!executeOp)
      return failure();
    auto it = originalTypes.find(executeOp);
    if (it == originalTypes.end())
      return failure();
    ArrayRef<Type> resultTypes = it->second;

    // The buffers are the trailing arguments of the body.
    unsigned numBuffers = llvm::count_if(resultTypes, [&](Type type) {
      return isSRetResult(type, getTypeConverter()->convertType(type));
    });
    auto buffers =
        executeOp.getBody().front().getArguments().take_back(numBuffers);
    SmallVector<Value> outputs;
    unsigned bufferIndex = 0;
    for (auto [type, output] :
         llvm::zip_equal(resultTypes, adaptor.getOutputs())) {
      if (isSRetResult(type, getTypeConverter()->convertType(type)))
        RefCopyOp::create(rewriter, op.getLoc(), buffers[bufferIndex++],
                          output);
      else
        outputs.push_back(output);
    }
    rewriter.replaceOpWithNewOp<arc::OutputOp>(op, outputs);
    return success();
  }

  ExecuteResultTypes &originalTypes;
};

/// Store the tag value `tag` into the variant referenced by `ref`.
static void storeVariantTag(Value ref, uint64_t tag, OpBuilder &builder,
                            Location loc) {
  Value tagRef = RefVariantTagOp::create(builder, loc, ref);
  auto tagType = cast<IntegerType>(cast<RefType>(tagRef.getType()).getType());
  Value tagValue = hw::ConstantOp::create(builder, loc, tagType, tag);
  RefStoreOp::create(builder, loc, tagValue, tagRef);
}

/// Compare the tag of the variant referenced by `ref` against `tag`.
static Value compareVariantTag(Value ref, uint64_t tag, OpBuilder &builder,
                               Location loc) {
  Value tagRef = RefVariantTagOp::create(builder, loc, ref);
  Value tagValue = RefLoadOp::create(builder, loc, tagRef);
  Value expected = hw::ConstantOp::create(
      builder, loc, cast<IntegerType>(tagValue.getType()), tag);
  return comb::ICmpOp::create(builder, loc, comb::ICmpPredicate::eq, tagValue,
                              expected);
}

// The tag of a variant holds the index of the held alternative plus one, or
// zero if the variant is valueless.

struct ConvertVariantCreate : public OpConversionPattern<sim::VariantCreateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::VariantCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = getTypeConverter()->convertType(op.getType());
    Value alloc = allocBuffer(newType, rewriter, op.getLoc());
    unsigned index = op.getAlternativeIndex();
    storeVariantTag(alloc, index + 1, rewriter, op.getLoc());
    Value payload = getFieldRef(alloc, index, rewriter, op.getLoc());
    storeOrCopy(adaptor.getInput(), payload, rewriter, op.getLoc());
    rewriter.replaceOp(op, finishBuffer(alloc, rewriter, op.getLoc()));
    return success();
  }
};

struct ConvertValuelessVariant
    : public OpConversionPattern<sim::ValuelessVariantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::ValuelessVariantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = getTypeConverter()->convertType(op.getType());
    Value alloc = allocBuffer(newType, rewriter, op.getLoc());
    storeVariantTag(alloc, 0, rewriter, op.getLoc());
    rewriter.replaceOp(op, finishBuffer(alloc, rewriter, op.getLoc()));
    return success();
  }
};

/// Lowers `sim.variant_extract` to a payload view. Leaf payloads are loaded,
/// aggregate payloads are accessed in place.
struct ConvertVariantExtract
    : public OpConversionPattern<sim::VariantExtractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::VariantExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, extractField(adaptor.getInput(),
                                        op.getAlternativeIndex(), op.getType(),
                                        *getTypeConverter(), rewriter,
                                        op.getLoc()));
    return success();
  }
};

struct ConvertVariantContains
    : public OpConversionPattern<sim::VariantContainsOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::VariantContainsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, compareVariantTag(adaptor.getInput(),
                                             op.getAlternativeIndex() + 1,
                                             rewriter, op.getLoc()));
    return success();
  }
};

struct ConvertVariantIsValueless
    : public OpConversionPattern<sim::VariantIsValuelessOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::VariantIsValuelessOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(
        op, compareVariantTag(adaptor.getVariant(), 0, rewriter, op.getLoc()));
    return success();
  }
};

/// Lowers `ub.poison` of an aggregate to an uninitialized buffer, which holds
/// an arbitrary value.
struct ConvertPoison : public OpConversionPattern<ub::PoisonOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ub::PoisonOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newType =
        dyn_cast<RefType>(getTypeConverter()->convertType(op.getType()));
    if (!newType)
      return failure();
    Value alloc = allocBuffer(newType, rewriter, op.getLoc());
    rewriter.replaceOp(op, finishBuffer(alloc, rewriter, op.getLoc()));
    return success();
  }
};

/// Lowers `comb.mux` and `arith.select` of aggregates to a selection of the
/// references. No copy is needed, since the inputs are never modified.
template <typename OpTy>
struct ConvertSelect : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpTy::Adaptor;

  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = this->getTypeConverter()->convertType(op.getType());
    // Both ops take the condition, true value, and false value in this order.
    auto operands = adaptor.getOperands();
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, newType, operands[0],
                                                 operands[1], operands[2]);
    return success();
  }
};

/// Lowers a load of an entire array to a copy into a local buffer, such that
/// later writes to the referenced memory are not observed through the loaded
/// value.
struct ConvertRefLoad : public OpConversionPattern<RefLoadOp> {
  using OpConversionPattern<RefLoadOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(RefLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<RefType>(getTypeConverter()->convertType(op.getType())))
      return failure();
    Value buffer = cloneRef(adaptor.getRef(), rewriter, op.getLoc());
    rewriter.replaceOp(op, finishBuffer(buffer, rewriter, op.getLoc()));
    return success();
  }
};

/// Lowers a store of an entire array to a copy from the array's buffer.
struct ConvertRefStore : public OpConversionPattern<RefStoreOp> {
  using OpConversionPattern<RefStoreOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(RefStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<RefType>(adaptor.getValue().getType()))
      return failure();
    rewriter.replaceOpWithNewOp<RefCopyOp>(op, adaptor.getRef(),
                                           adaptor.getValue());
    return success();
  }
};

struct ConvertUnrealizedConversionCast
    : public OpConversionPattern<UnrealizedConversionCastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto result = convertOpResultTypes(op, adaptor.getOperands(),
                                       *getTypeConverter(), rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }
};

} // namespace

/// Replace the unrealized conversion casts between aggregates and references
/// left behind by the conversion with loads and stores.
///
/// A reference produced by the conversion may be followed by writes that fill
/// in its contents, such that the aggregate value can only be loaded from it
/// right before its users. This is valid since a buffer holding a converted
/// aggregate value is never written again once the converted op has been
/// lowered.
static void resolveMaterializations(Operation *root) {
  SmallVector<UnrealizedConversionCastOp> toValue, toRef;
  root->walk([&](UnrealizedConversionCastOp op) {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return;
    Type inputType = op.getOperand(0).getType();
    Type resultType = op.getResult(0).getType();
    auto inputRefType = dyn_cast<RefType>(inputType);
    auto resultRefType = dyn_cast<RefType>(resultType);
    if (inputRefType && inputRefType.getType() == resultType)
      toValue.push_back(op);
    else if (resultRefType && resultRefType.getType() == inputType)
      toRef.push_back(op);
  });

  OpBuilder builder(root->getContext());
  DenseSet<Operation *> erased;
  for (auto cast : toValue) {
    Value ref = cast.getOperand(0);
    for (OpOperand &use : llvm::make_early_inc_range(cast->getUses())) {
      // Turning the value back into a reference yields the original reference.
      auto user = dyn_cast<UnrealizedConversionCastOp>(use.getOwner());
      if (user && user->getNumResults() == 1 &&
          user.getResult(0).getType() == ref.getType()) {
        user.getResult(0).replaceAllUsesWith(ref);
        erased.insert(user);
        user.erase();
        continue;
      }
      builder.setInsertionPoint(use.getOwner());
      use.set(RefLoadOp::create(builder, cast.getLoc(), ref));
    }
    cast.erase();
  }

  for (auto cast : toRef) {
    if (erased.contains(cast))
      continue;
    if (!cast->use_empty()) {
      builder.setInsertionPoint(cast);
      Value alloc =
          allocBuffer(cast.getResult(0).getType(), builder, cast.getLoc());
      RefStoreOp::create(builder, cast.getLoc(), cast.getOperand(0), alloc);
      cast.getResult(0).replaceAllUsesWith(
          finishBuffer(alloc, builder, cast.getLoc()));
    }
    cast.erase();
  }
}

/// Check whether `type` contains a union.
static bool containsUnion(Type type) {
  bool found = false;
  type.walk([&](UnionType) { found = true; });
  return found;
}

void LowerAggregatesPass::runOnOperation() {
  // Unions are not supported. Reject them upfront with a clear error, instead
  // of failing somewhere in the conversion.
  auto result = getOperation().walk([&](Operation *op) {
    auto hasUnion = [](TypeRange types) {
      return llvm::any_of(types, containsUnion);
    };
    bool foundUnion =
        hasUnion(op->getOperandTypes()) || hasUnion(op->getResultTypes());
    if (auto func = dyn_cast<FunctionOpInterface>(op))
      foundUnion |=
          hasUnion(func.getArgumentTypes()) || hasUnion(func.getResultTypes());
    for (auto &region : op->getRegions())
      for (auto &block : region)
        foundUnion |= hasUnion(block.getArgumentTypes());
    if (!foundUnion)
      return WalkResult::advance();
    op->emitOpError("uses a union type, which is not supported by Arc");
    return WalkResult::interrupt();
  });
  if (result.wasInterrupted())
    return signalPassFailure();

  TypeConverter converter;
  ConversionTarget target(getContext());
  RewritePatternSet patterns(&getContext());

  converter.addConversion([](Type type) { return type; });
  // Aggregate values are immutable borrows of their buffers.
  converter.addConversion(
      [](ArrayType type) { return RefType::get(type, RefKind::Readonly); });
  converter.addConversion(
      [](StructType type) { return RefType::get(type, RefKind::Readonly); });
  converter.addConversion([](sim::VariantType type) {
    return RefType::get(type, RefKind::Readonly);
  });

  target.markUnknownOpDynamicallyLegal(
      [&](Operation *op) { return converter.isLegal(op); });
  target.addDynamicallyLegalOp<ExecuteOp>([&](ExecuteOp op) {
    return converter.isLegal(op) && converter.isLegal(&op.getBody());
  });
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp func) {
    FunctionType fty = func.getFunctionType();
    return converter.isLegal(fty.getInputs()) &&
           converter.isLegal(fty.getResults()) &&
           converter.isLegal(&func.getBody());
  });
  // References keep their array type. Loads and stores of entire arrays become
  // copies between buffers.
  target.addDynamicallyLegalOp<RefLoadOp>(
      [&](RefLoadOp op) { return converter.isLegal(op.getType()); });
  target.addDynamicallyLegalOp<RefStoreOp>([&](RefStoreOp op) {
    return converter.isLegal(op.getValue().getType());
  });

  // Remember the original function signatures. The conversion of the returns
  // needs them to know which values are returned through sret buffers.
  DenseMap<Operation *, FunctionType> originalTypes;
  getOperation().walk([&](func::FuncOp func) {
    originalTypes.insert({func, func.getFunctionType()});
  });

  SymbolTable symbolTable(getOperation());
  DenseMap<ConvertAggregateConstant::GlobalKey, RefGlobalOp> globals;
  patterns
      .add<ConvertFunc, ConvertCall, ConvertArrayGet, ConvertArrayInject,
           ConvertArraySlice, ConvertArrayConcat, ConvertArrayCreate,
           ConvertSelect<comb::MuxOp>, ConvertSelect<arith::SelectOp>,
           ConvertPoison, ConvertRefLoad, ConvertRefStore, ConvertStructCreate,
           ConvertStructExtract, ConvertStructExplode, ConvertStructInject,
           ConvertValuelessVariant, ConvertVariantContains,
           ConvertVariantCreate, ConvertVariantExtract,
           ConvertVariantIsValueless, ConvertUnrealizedConversionCast>(
          converter, &getContext());
  patterns.add<ConvertReturn>(converter, &getContext(), originalTypes);
  ExecuteResultTypes executeResultTypes;
  patterns.add<ConvertExecute, ConvertExecuteOutput>(converter, &getContext(),
                                                     executeResultTypes);
  patterns.add<ConvertAggregateConstant>(converter, &getContext(), symbolTable,
                                         globals);

  // Thread references through control flow. Structured control flow is
  // converted in place; unstructured control flow by converting the operands
  // of branches. The block arguments are converted along with the function.
  scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                       target);
  populateBranchOpInterfaceTypeConversionPattern(patterns, converter);

  // Materializations between arrays and references are inserted as unrealized
  // conversion casts and resolved after the conversion. See
  // `resolveMaterializations`.
  ConversionConfig config;
  config.allowPatternRollback = false;
  config.buildMaterializations = false;
  if (failed(applyPartialConversion(getOperation(), target, std::move(patterns),
                                    config))) {
    return signalPassFailure();
  }
  resolveMaterializations(getOperation());
}

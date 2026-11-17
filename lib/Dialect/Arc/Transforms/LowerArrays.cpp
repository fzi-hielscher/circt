//===- LowerArrays.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cassert>
#include <utility>

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "circt/Dialect/Arc/ArcTypes.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "arc-lower-arrays"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_LOWERARRAYS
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
struct LowerArraysPass : public arc::impl::LowerArraysBase<LowerArraysPass> {
  LowerArraysPass() = default;
  LowerArraysPass(const LowerArraysPass &pass) : LowerArraysPass() {}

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

/// Allocate a new local buffer and copy the value referenced by `ref` into it.
Value cloneRef(Value ref, OpBuilder &builder, Location loc) {
  auto refType = cast<RefType>(ref.getType());
  Value alloc = RefAllocOp::create(
      builder, loc, RefType::get(refType.getType(), RefKind::Local));
  RefCopyOp::create(builder, loc, alloc, ref);
  return alloc;
}

struct ConvertFunc : public OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    TypeConverter::SignatureConversion conversion(op.getNumArguments());

    SmallVector<Type> newArgTypes;
    SmallVector<Type> newResultTypes;
    assert(op.getBody().getBlocks().size() == 1);

    // Any array-typed results become parameters.
    Operation *ret = op.getBody().front().getTerminator();
    for (Value result : ret->getOperands()) {
      if (isa<ArrayType>(result.getType())) {
        Type newType = converter.convertType(result.getType());
        conversion.addInputs(newType);
        newArgTypes.push_back(newType);
      }
    }

    if (failed(converter.convertTypes(op.getArgumentTypes(), newArgTypes)) ||
        failed(converter.convertTypes(op.getResultTypes(), newResultTypes))) {
      return failure();
    }

    if (failed(converter.convertSignatureArgs(op.getArgumentTypes(),
                                              conversion)) ||
        failed(rewriter.convertRegionTypes(&op.getBody(), converter,
                                           &conversion))) {
      return failure();
    }

    rewriter.modifyOpInPlace(op, [&] {
      op.setType(FunctionType::get(getContext(), newArgTypes, newResultTypes));
    });

    return success();
  }
};

struct ConvertReturn : public OpConversionPattern<func::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Copy every returned array into its sret buffer and return the buffer.
    func::FuncOp func = op->getParentOfType<func::FuncOp>();
    int sretIndex = 0;
    SmallVector<Value> newOperands;
    for (Value operand : adaptor.getOperands()) {
      if (isa<RefType>(operand.getType())) {
        Value arg = func.getArgument(sretIndex++);
        RefCopyOp::create(rewriter, op.getLoc(), arg, operand);
        newOperands.push_back(arg);
      } else {
        newOperands.push_back(operand);
      }
    }
    rewriter.modifyOpInPlace(op, [&] { op->setOperands(newOperands); });
    return success();
  }
};

struct ConvertCall : public OpConversionPattern<func::CallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> newOperands;
    for (Type resultType : op.getResultTypes()) {
      auto arrayType = dyn_cast<ArrayType>(resultType);
      if (!arrayType)
        continue;
      Value alloc = RefAllocOp::create(rewriter, op.getLoc(),
                                       RefType::get(arrayType, RefKind::Local));
      newOperands.push_back(alloc);
    }
    for (Value operand : adaptor.getOperands()) {
      newOperands.push_back(operand);
    }

    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(),
                                                resultTypes))) {
      return failure();
    }

    auto newCall = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                        resultTypes, newOperands);
    newCall->setDiscardableAttrs(op->getDiscardableAttrDictionary());

    rewriter.replaceOp(op, newCall);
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
    // Copy the constant into a local buffer, since array values are owned by
    // the IR and may be modified in place.
    Value constant = RefGetGlobalOp::create(
        rewriter, op.getLoc(),
        RefType::get(newType.getType(), RefKind::Readonly),
        global.getSymNameAttr());
    rewriter.replaceOp(op, cloneRef(constant, rewriter, op.getLoc()));
    return success();
  }

  SymbolTable &symbolTable;
  DenseMap<GlobalKey, RefGlobalOp> &globals;
};

struct ConvertArrayGet : public OpConversionPattern<ArrayGetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::ArrayGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value index = asIndex(op.getIndex(), rewriter);
    Value element = RefArrayElementOp::create(rewriter, op.getLoc(),
                                              adaptor.getInput(), index);
    rewriter.replaceOpWithNewOp<RefLoadOp>(op, element);
    return success();
  }
};

struct ConvertArrayInject : public OpConversionPattern<ArrayInjectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayInjectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Copy the input array before modifying it, since it may still be used.
    Value index = asIndex(op.getIndex(), rewriter);
    Value dest = cloneRef(adaptor.getInput(), rewriter, op.getLoc());
    Value element =
        RefArrayElementOp::create(rewriter, op.getLoc(), dest, index);
    RefStoreOp::create(rewriter, op.getLoc(), adaptor.getElement(), element);
    rewriter.replaceOp(op, dest);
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
    Value index = asIndex(op.getLowIndex(), rewriter);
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
    Value dest = RefAllocOp::create(rewriter, op.getLoc(), destType);

    // ArrayConcatOp's operands are ordered from most significant to least
    // significant.
    int offset = getNumElements(destType);
    for (Value operand : adaptor.getOperands()) {
      offset -= getNumElements(operand.getType());
      Value index =
          arith::ConstantIndexOp::create(rewriter, op.getLoc(), offset);
      Value destSlice = RefArraySliceOp::create(rewriter, op.getLoc(),
                                                operand.getType(), dest, index);
      RefCopyOp::create(rewriter, op.getLoc(), destSlice, operand);
    }
    assert(offset == 0);
    rewriter.replaceOp(op, dest);
    return success();
  }
};

struct ConvertArrayCreate : public OpConversionPattern<ArrayCreateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = getTypeConverter()->convertType(op.getType());
    Value alloc = RefAllocOp::create(rewriter, op.getLoc(), newType);
    // ArrayCreateOp's operands are ordered from most significant to least
    // significant.
    auto inputs = adaptor.getInputs();
    for (auto [i, input] : llvm::enumerate(inputs)) {
      Value index = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                   inputs.size() - i - 1);
      Value element =
          RefArrayElementOp::create(rewriter, op.getLoc(), alloc, index);
      RefStoreOp::create(rewriter, op.getLoc(), input, element);
    }
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

struct ConvertMux : public OpConversionPattern<comb::MuxOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comb::MuxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = getTypeConverter()->convertType(op.getType());
    Value newOp = arith::SelectOp::create(
        rewriter, op.getLoc(), newType, adaptor.getCond(),
        adaptor.getTrueValue(), adaptor.getFalseValue());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

// Identifies a return of an sret buffer that was filled by copying a freshly
// allocated buffer into it. Replaces the allocated buffer with the sret buffer
// and removes the copy.
struct OptimizeReturnOfAlloc : public OpRewritePattern<func::ReturnOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(func::ReturnOp op,
                                PatternRewriter &rewriter) const override {
    bool changed = false;

    // The copies into the sret buffers immediately precede the return.
    for (Operation *prev = op->getPrevNode(); prev;) {
      auto copy = dyn_cast<RefCopyOp>(prev);
      if (!copy)
        break;
      prev = prev->getPrevNode();

      // The destination must be an sret buffer only used by the copy and the
      // return, and the source must be an allocated buffer.
      auto arg = dyn_cast<BlockArgument>(copy.getDest());
      if (!arg || arg.getOwner() != op->getBlock() ||
          !llvm::all_of(arg.getUsers(), [&](Operation *user) {
            return user == copy || user == op;
          }))
        continue;
      auto alloc = getDefiningAlloc(copy.getSource());
      if (!alloc || alloc->getBlock() != op->getBlock())
        continue;

      rewriter.replaceAllUsesWith(alloc, arg);
      rewriter.eraseOp(copy);
      rewriter.eraseOp(alloc);
      changed = true;
    }
    return success(changed);
  }

  /// Return the allocation that provides the buffer referenced by `ref`. Looks
  /// through calls, which return the sret buffers passed to them.
  static RefAllocOp getDefiningAlloc(Value ref) {
    if (auto call = ref.getDefiningOp<func::CallOp>()) {
      // The sret buffers are passed as the leading operands, one for each
      // returned reference.
      unsigned resultNumber = cast<OpResult>(ref).getResultNumber();
      unsigned sretIndex = llvm::count_if(
          call.getResults().take_front(resultNumber),
          [](Value result) { return isa<RefType>(result.getType()); });
      ref = call.getOperand(sretIndex);
    }
    return ref.getDefiningOp<RefAllocOp>();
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
    rewriter.replaceOp(op, cloneRef(adaptor.getRef(), rewriter, op.getLoc()));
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

/// Replace the unrealized conversion casts between arrays and array references
/// left behind by the conversion with loads and stores.
///
/// A reference produced by the conversion may be followed by writes that fill
/// in its contents, such that the array value can only be loaded from it right
/// before its users. This is valid since a buffer holding a converted array
/// value is never written again once the converted op has been lowered.
static void resolveMaterializations(Operation *root) {
  SmallVector<UnrealizedConversionCastOp> toArray, toRef;
  root->walk([&](UnrealizedConversionCastOp op) {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return;
    Type inputType = op.getOperand(0).getType();
    Type resultType = op.getResult(0).getType();
    if (isa<RefType>(inputType) && isa<ArrayType>(resultType))
      toArray.push_back(op);
    else if (isa<ArrayType>(inputType) && isa<RefType>(resultType))
      toRef.push_back(op);
  });

  OpBuilder builder(root->getContext());
  DenseSet<Operation *> erased;
  for (auto cast : toArray) {
    Value ref = cast.getOperand(0);
    for (OpOperand &use : llvm::make_early_inc_range(cast->getUses())) {
      // Turning the array back into a reference yields the original reference.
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
      Value alloc = RefAllocOp::create(builder, cast.getLoc(),
                                       cast.getResult(0).getType());
      RefStoreOp::create(builder, cast.getLoc(), cast.getOperand(0), alloc);
      cast.getResult(0).replaceAllUsesWith(alloc);
    }
    cast.erase();
  }
}

void LowerArraysPass::runOnOperation() {
  TypeConverter converter;
  ConversionTarget target(getContext());
  RewritePatternSet patterns(&getContext());

  converter.addConversion([](Type type) { return type; });
  converter.addConversion([&converter](ArrayType type) -> Type {
    Type newElem = converter.convertType(type.getElementType());
    // Don't convert nested array types.
    if (newElem != type.getElementType())
      return type;
    return RefType::get(type, RefKind::Local);
  });

  // Arrays within structs or unions always use !hw.array.
  target.addLegalOp<StructCreateOp, StructInjectOp, StructExtractOp,
                    StructExplodeOp, UnionCreateOp, UnionExtractOp>();
  target.markUnknownOpDynamicallyLegal(
      [&](Operation *op) { return converter.isLegal(op); });
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp func) {
    FunctionType fty = func.getFunctionType();
    return converter.isLegal(fty.getInputs()) &&
           converter.isLegal(fty.getResults());
  });
  // An ArrayGetOp may legally return an array if the input type was a nested
  // array. Similarly for ArrayCreateOp and ArrayInjectOp.
  target.addDynamicallyLegalOp<ArrayGetOp>([&](ArrayGetOp op) {
    return converter.isLegal(op.getInput().getType());
  });
  target.addDynamicallyLegalOp<ArrayCreateOp, ArrayInjectOp>(
      [&](Operation *op) {
        return converter.isLegal(op->getResult(0).getType());
      });
  // References keep their array type. Loads and stores of entire arrays become
  // copies between buffers.
  target.addDynamicallyLegalOp<RefLoadOp>(
      [&](RefLoadOp op) { return converter.isLegal(op.getType()); });
  target.addDynamicallyLegalOp<RefStoreOp>([&](RefStoreOp op) {
    return converter.isLegal(op.getValue().getType());
  });

  SymbolTable symbolTable(getOperation());
  DenseMap<ConvertAggregateConstant::GlobalKey, RefGlobalOp> globals;
  patterns.add<ConvertFunc, ConvertReturn, ConvertCall, ConvertArrayGet,
               ConvertArrayInject, ConvertArraySlice, ConvertArrayConcat,
               ConvertArrayCreate, ConvertMux, ConvertRefLoad, ConvertRefStore,
               ConvertUnrealizedConversionCast>(converter, &getContext());
  patterns.add<ConvertAggregateConstant>(converter, &getContext(), symbolTable,
                                         globals);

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

  // Apply some cleanup patterns to optimize away RefAllocOps.
  RewritePatternSet cleanupPatterns(&getContext());
  cleanupPatterns.add<OptimizeReturnOfAlloc>(&getContext());
  if (failed(
          applyPatternsGreedily(getOperation(), std::move(cleanupPatterns)))) {
    return signalPassFailure();
  }
}

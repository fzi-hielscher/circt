//===- LowerArcToLLVM.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Conversion/ArcToLLVM.h"
#include "circt/Conversion/CombToArith.h"
#include "circt/Conversion/CombToLLVM.h"
#include "circt/Conversion/HWToLLVM.h"
#include "circt/Dialect/Arc/ArcConstants.h"
#include "circt/Dialect/Arc/ArcDataLayout.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcTypes.h"
#include "circt/Dialect/Arc/ModelInfo.h"
#include "circt/Dialect/Arc/Runtime/Common.h"
#include "circt/Dialect/Arc/Runtime/FmtDescriptor.h"
#include "circt/Dialect/Arc/Runtime/JITBind.h"
#include "circt/Dialect/Arc/Runtime/TraceTaps.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/LLHD/LLHDTypes.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Dialect/Sim/SimOps.h"
#include "circt/Support/ConversionPatternSet.h"
#include "circt/Support/Namespace.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include <cstddef>

#define DEBUG_TYPE "lower-arc-to-llvm"

namespace circt {
#define GEN_PASS_DEF_LOWERARCTOLLVM
#include "circt/Conversion/Passes.h.inc"
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;
using namespace hw;
using namespace runtime;

//===----------------------------------------------------------------------===//
// Lowering Patterns
//===----------------------------------------------------------------------===//

// The context layout assumed by the lowering must match the runtime's
// `ArcState` struct.
static_assert(offsetof(ArcState, time) == arc::kTimeOffset,
              "Unexpected offset of the time field");
static_assert(offsetof(ArcState, terminateFlag) == arc::kTerminateFlagOffset,
              "Unexpected offset of the terminate flag field");
static_assert(offsetof(ArcState, nextWakeup) == arc::kNextWakeupOffset,
              "Unexpected offset of the next wakeup field");
static_assert(offsetof(ArcState, modelState) == arc::kStateOffset,
              "Unexpected offset of the model state");

/// Create a pointer to the given byte offset relative to a context pointer.
static Value createContextGEP(OpBuilder &builder, Location loc, Value context,
                              unsigned offset) {
  return LLVM::GEPOp::create(builder, loc, context.getType(),
                             builder.getI8Type(), context,
                             LLVM::GEPArg(offset));
}

static llvm::Twine evalSymbolFromModelName(StringRef modelName) {
  return modelName + "_eval";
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

struct ModelOpLowering : public OpConversionPattern<arc::ModelOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::ModelOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    {
      IRRewriter::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(&op.getBodyBlock());
      func::ReturnOp::create(rewriter, op.getLoc());
    }
    auto funcName =
        rewriter.getStringAttr(evalSymbolFromModelName(op.getName()));
    auto funcType =
        rewriter.getFunctionType(op.getBody().getArgumentTypes(), {});
    auto func =
        mlir::func::FuncOp::create(rewriter, op.getLoc(), funcName, funcType);
    rewriter.inlineRegionBefore(op.getRegion(), func.getBody(), func.end());
    rewriter.eraseOp(op);
    return success();
  }
};

/// Allocation ops have been placed by the state allocation pass and their
/// results replaced with explicit accessors. They only remain to provide
/// metadata about the allocated states and can be dropped.
template <class ConcreteOp>
struct AllocStateLikeOpLowering : public OpConversionPattern<ConcreteOp> {
  using OpConversionPattern<ConcreteOp>::OpConversionPattern;
  using OpAdaptor = typename ConcreteOp::Adaptor;

  LogicalResult
  matchAndRewrite(ConcreteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (!op->hasAttr("offset") || !op->use_empty())
      return rewriter.notifyMatchFailure(
          op, "state must be allocated before lowering");
    rewriter.eraseOp(op);
    return success();
  }
};

struct StateReadOpLowering : public OpConversionPattern<arc::StateReadOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::StateReadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = typeConverter->convertType(op.getType());
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, type, adaptor.getState());
    return success();
  }
};

struct StateWriteOpLowering : public OpConversionPattern<arc::StateWriteOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::StateWriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getValue(),
                                               adaptor.getState());
    return success();
  }
};

struct AsContextOpLowering : public OpConversionPattern<arc::AsContextOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::AsContextOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    // Context, root storage and instances resolve to the same pointer
    rewriter.replaceOp(op, adaptor.getInput());
    return llvm::success();
  }
};

//===----------------------------------------------------------------------===//
// Time Operations Lowering
//===----------------------------------------------------------------------===//

struct CurrentTimeOpLowering : public OpConversionPattern<arc::CurrentTimeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::CurrentTimeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    Value ptr = createContextGEP(rewriter, op.getLoc(), adaptor.getArcContext(),
                                 arc::kTimeOffset);
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, rewriter.getI64Type(), ptr);
    return success();
  }
};

// Lower `llhd.constant_time` to an `i64` LLVM constant holding the time in
// femtoseconds. Time attributes with non-zero delta, units smaller
// than `fs`, or values that overflow `i64` femtoseconds are rejected.
struct ConstantTimeOpLowering
    : public OpConversionPattern<llhd::ConstantTimeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(llhd::ConstantTimeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto attr = op.getValue();
    if (attr.getDelta() != 0)
      return rewriter.notifyMatchFailure(
          op, "non-zero delta time component is not supported");
    uint64_t value = attr.getTime();
    StringRef unit = attr.getTimeUnit();
    uint64_t scale;
    if (unit == "fs")
      scale = 1;
    else if (unit == "ps")
      scale = 1'000ULL;
    else if (unit == "ns")
      scale = 1'000'000ULL;
    else if (unit == "us")
      scale = 1'000'000'000ULL;
    else if (unit == "ms")
      scale = 1'000'000'000'000ULL;
    else if (unit == "s")
      scale = 1'000'000'000'000'000ULL;
    else
      return rewriter.notifyMatchFailure(
          op, "time units smaller than `fs` are not supported");
    if (value > std::numeric_limits<uint64_t>::max() / scale)
      return rewriter.notifyMatchFailure(
          op, "time value does not fit into `i64` femtoseconds");
    rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(op, rewriter.getI64Type(),
                                                  value * scale);
    return success();
  }
};

// `llhd.int_to_time` is a no-op
struct IntToTimeOpLowering : public OpConversionPattern<llhd::IntToTimeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(llhd::IntToTimeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

// `llhd.time_to_int` is a no-op
struct TimeToIntOpLowering : public OpConversionPattern<llhd::TimeToIntOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(llhd::TimeToIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Memory and Storage Lowering
//===----------------------------------------------------------------------===//

struct ContextStateOffsetOpLowering
    : public OpConversionPattern<arc::ContextStateOffsetOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::ContextStateOffsetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    rewriter.replaceOp(
        op, createContextGEP(rewriter, op.getLoc(), adaptor.getArcContext(),
                             arc::kStateOffset + op.getOffset()));
    return success();
  }
};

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

/// A dummy lowering for clock gates to an AND gate.
struct ClockGateOpLowering : public OpConversionPattern<seq::ClockGateOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(seq::ClockGateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    rewriter.replaceOpWithNewOp<LLVM::AndOp>(op, adaptor.getInput(),
                                             adaptor.getEnable());
    return success();
  }
};

/// Lower 'seq.clock_inv x' to 'llvm.xor x true'
struct ClockInvOpLowering : public OpConversionPattern<seq::ClockInverterOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(seq::ClockInverterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto constTrue = LLVM::ConstantOp::create(rewriter, op->getLoc(),
                                              rewriter.getI1Type(), 1);
    rewriter.replaceOpWithNewOp<LLVM::XOrOp>(op, adaptor.getInput(), constTrue);
    return success();
  }
};

struct ZeroCountOpLowering : public OpConversionPattern<arc::ZeroCountOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::ZeroCountOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Use poison when input is zero.
    IntegerAttr isZeroPoison = rewriter.getBoolAttr(true);

    if (op.getPredicate() == arc::ZeroCountPredicate::leading) {
      rewriter.replaceOpWithNewOp<LLVM::CountLeadingZerosOp>(
          op, adaptor.getInput().getType(), adaptor.getInput(), isZeroPoison);
      return success();
    }

    rewriter.replaceOpWithNewOp<LLVM::CountTrailingZerosOp>(
        op, adaptor.getInput().getType(), adaptor.getInput(), isZeroPoison);
    return success();
  }
};

struct SeqConstClockLowering : public OpConversionPattern<seq::ConstClockOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(seq::ConstClockOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(
        op, rewriter.getI1Type(), static_cast<int64_t>(op.getValue()));
    return success();
  }
};

template <typename OpTy>
struct ReplaceOpWithInputPattern : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpTy::Adaptor;
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Simulation Orchestration Lowering Patterns
//===----------------------------------------------------------------------===//

namespace {

struct ModelInfoMap {
  size_t numStateBytes;
  llvm::DenseMap<StringRef, StateInfo> states;
  mlir::FlatSymbolRefAttr initialFnSymbol;
  mlir::FlatSymbolRefAttr finalFnSymbol;
};

template <typename OpTy>
struct ModelAwarePattern : public OpConversionPattern<OpTy> {
  ModelAwarePattern(const TypeConverter &typeConverter, MLIRContext *context,
                    llvm::DenseMap<StringRef, ModelInfoMap> &modelInfo)
      : OpConversionPattern<OpTy>(typeConverter, context),
        modelInfo(modelInfo) {}

protected:
  Value createPtrToPortState(ConversionPatternRewriter &rewriter, Location loc,
                             Value state, const StateInfo &port) const {
    return createContextGEP(rewriter, loc, state,
                            arc::kStateOffset + port.offset);
  }

  llvm::DenseMap<StringRef, ModelInfoMap> &modelInfo;
};

/// Lowers SimInstantiateOp to a malloc and memset call. This pattern will
/// mutate the global module.
struct SimInstantiateOpLowering
    : public ModelAwarePattern<arc::SimInstantiateOp> {
  using ModelAwarePattern::ModelAwarePattern;

  LogicalResult
  matchAndRewrite(arc::SimInstantiateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto modelIt = modelInfo.find(
        cast<SimModelInstanceType>(op.getBody().getArgument(0).getType())
            .getModel()
            .getValue());
    ModelInfoMap &model = modelIt->second;

    bool useRuntime = op.getRuntimeModel().has_value();

    ModuleOp moduleOp = op->getParentOfType<ModuleOp>();
    if (!moduleOp)
      return failure();

    ConversionPatternRewriter::InsertionGuard guard(rewriter);

    // FIXME: like the rest of MLIR, this assumes sizeof(intptr_t) ==
    // sizeof(size_t) on the target architecture.
    Type convertedIndex = typeConverter->convertType(rewriter.getIndexType());
    Location loc = op.getLoc();
    Value allocated;

    if (useRuntime) {
      // The instance is using the runtime library
      auto ptrTy = LLVM::LLVMPointerType::get(getContext());

      Value runtimeArgs;
      // If present, materialize the runtime argument string on the stack
      if (op.getRuntimeArgs().has_value()) {
        SmallVector<int8_t> argStringVec(op.getRuntimeArgsAttr().begin(),
                                         op.getRuntimeArgsAttr().end());
        argStringVec.push_back('\0');
        auto strAttr = mlir::DenseElementsAttr::get(
            mlir::RankedTensorType::get({(int64_t)argStringVec.size()},
                                        rewriter.getI8Type()),
            llvm::ArrayRef(argStringVec));

        auto arrayCst = LLVM::ConstantOp::create(
            rewriter, loc,
            LLVM::LLVMArrayType::get(rewriter.getI8Type(), argStringVec.size()),
            strAttr);
        auto cst1 = LLVM::ConstantOp::create(rewriter, loc,
                                             rewriter.getI32IntegerAttr(1));
        runtimeArgs = LLVM::AllocaOp::create(rewriter, loc, ptrTy,
                                             arrayCst.getType(), cst1);
        LLVM::LifetimeStartOp::create(rewriter, loc, runtimeArgs);
        LLVM::StoreOp::create(rewriter, loc, arrayCst, runtimeArgs);
      } else {
        runtimeArgs = LLVM::ZeroOp::create(rewriter, loc, ptrTy).getResult();
      }
      // Call the state allocation function
      auto rtModelPtr = LLVM::AddressOfOp::create(rewriter, loc, ptrTy,
                                                  op.getRuntimeModelAttr())
                            .getResult();
      allocated =
          LLVM::CallOp::create(rewriter, loc, {ptrTy},
                               runtime::APICallbacks::symNameAllocInstance,
                               {rtModelPtr, runtimeArgs})
              .getResult();

      if (op.getRuntimeArgs().has_value())
        LLVM::LifetimeEndOp::create(rewriter, loc, runtimeArgs);

    } else {
      // The instance is not using the runtime library
      FailureOr<LLVM::LLVMFuncOp> mallocFunc =
          LLVM::lookupOrCreateMallocFn(rewriter, moduleOp, convertedIndex);
      if (failed(mallocFunc))
        return mallocFunc;

      // Allocate the context followed by the model state.
      Value numStateBytes =
          LLVM::ConstantOp::create(rewriter, loc, convertedIndex,
                                   arc::kStateOffset + model.numStateBytes);
      allocated = LLVM::CallOp::create(rewriter, loc, mallocFunc.value(),
                                       ValueRange{numStateBytes})
                      .getResult();
      Value zero =
          LLVM::ConstantOp::create(rewriter, loc, rewriter.getI8Type(), 0);
      LLVM::MemsetOp::create(rewriter, loc, allocated, zero, numStateBytes,
                             false);
    }

    // Call the model's 'initial' function if present.
    if (model.initialFnSymbol) {
      auto initialFnType = LLVM::LLVMFunctionType::get(
          LLVM::LLVMVoidType::get(op.getContext()),
          {LLVM::LLVMPointerType::get(op.getContext())});
      LLVM::CallOp::create(rewriter, loc, initialFnType, model.initialFnSymbol,
                           ValueRange{allocated});
    }

    // Call the runtime's 'onInitialized' function if present.
    if (useRuntime)
      LLVM::CallOp::create(rewriter, loc, TypeRange{},
                           runtime::APICallbacks::symNameOnInitialized,
                           {allocated});

    // Execute the body.
    rewriter.inlineBlockBefore(&adaptor.getBody().getBlocks().front(), op,
                               {allocated});

    // Call the model's 'final' function if present.
    if (model.finalFnSymbol) {
      auto finalFnType = LLVM::LLVMFunctionType::get(
          LLVM::LLVMVoidType::get(op.getContext()),
          {LLVM::LLVMPointerType::get(op.getContext())});
      LLVM::CallOp::create(rewriter, loc, finalFnType, model.finalFnSymbol,
                           ValueRange{allocated});
    }

    if (useRuntime) {
      LLVM::CallOp::create(rewriter, loc, TypeRange{},
                           runtime::APICallbacks::symNameDeleteInstance,
                           {allocated});
    } else {
      FailureOr<LLVM::LLVMFuncOp> freeFunc =
          LLVM::lookupOrCreateFreeFn(rewriter, moduleOp);
      if (failed(freeFunc))
        return freeFunc;

      LLVM::CallOp::create(rewriter, loc, freeFunc.value(),
                           ValueRange{allocated});
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct SimSetInputOpLowering : public ModelAwarePattern<arc::SimSetInputOp> {
  using ModelAwarePattern::ModelAwarePattern;

  LogicalResult
  matchAndRewrite(arc::SimSetInputOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto modelIt =
        modelInfo.find(cast<SimModelInstanceType>(op.getInstance().getType())
                           .getModel()
                           .getValue());
    ModelInfoMap &model = modelIt->second;

    auto portIt = model.states.find(op.getInput());
    if (portIt == model.states.end()) {
      // If the port is not found in the state, it means the model does not
      // actually use it. Thus this operation is a no-op.
      rewriter.eraseOp(op);
      return success();
    }

    StateInfo &port = portIt->second;
    Value statePtr = createPtrToPortState(rewriter, op.getLoc(),
                                          adaptor.getInstance(), port);
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getValue(),
                                               statePtr);

    return success();
  }
};

struct SimGetPortOpLowering : public ModelAwarePattern<arc::SimGetPortOp> {
  using ModelAwarePattern::ModelAwarePattern;

  LogicalResult
  matchAndRewrite(arc::SimGetPortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto modelIt =
        modelInfo.find(cast<SimModelInstanceType>(op.getInstance().getType())
                           .getModel()
                           .getValue());
    ModelInfoMap &model = modelIt->second;

    auto type = typeConverter->convertType(op.getValue().getType());
    if (!type)
      return failure();
    auto portIt = model.states.find(op.getPort());
    if (portIt == model.states.end()) {
      // If the port is not found in the state, it means the model does not
      // actually set it. Thus this operation returns 0.
      rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(op, type, 0);
      return success();
    }

    StateInfo &port = portIt->second;
    Value statePtr = createPtrToPortState(rewriter, op.getLoc(),
                                          adaptor.getInstance(), port);
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, type, statePtr);

    return success();
  }
};

struct SimStepOpLowering : public ModelAwarePattern<arc::SimStepOp> {
  using ModelAwarePattern::ModelAwarePattern;

  LogicalResult
  matchAndRewrite(arc::SimStepOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    StringRef modelName = cast<SimModelInstanceType>(op.getInstance().getType())
                              .getModel()
                              .getValue();

    if (adaptor.getTimePostIncrement()) {
      // Increment time after step
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointAfter(op);
      auto arcContext =
          arc::AsContextOp::create(rewriter, op.getLoc(), op.getInstance());
      auto oldTime =
          arc::CurrentTimeOp::create(rewriter, op.getLoc(), arcContext);
      auto newTime = LLVM::AddOp::create(rewriter, op.getLoc(), oldTime,
                                         adaptor.getTimePostIncrement());
      arc::SimSetTimeOp::create(rewriter, op.getLoc(), op.getInstance(),
                                newTime);
    }

    StringAttr evalFunc =
        rewriter.getStringAttr(evalSymbolFromModelName(modelName));
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, mlir::TypeRange(), evalFunc,
                                              adaptor.getInstance());

    return success();
  }
};

// Stores the simulation time (i64 femtoseconds) in the model instance's
// context.
struct SimSetTimeOpLowering : public OpConversionPattern<arc::SimSetTimeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::SimSetTimeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    Value ptr = createContextGEP(rewriter, op.getLoc(), adaptor.getInstance(),
                                 arc::kTimeOffset);
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getTime(), ptr);
    return success();
  }
};

// Global string constants in the module.
class StringCache {
public:
  Value getOrCreate(OpBuilder &b, StringRef formatStr) {
    auto it = cache.find(formatStr);
    if (it != cache.end()) {
      return LLVM::AddressOfOp::create(b, b.getUnknownLoc(), it->second);
    }

    Location loc = b.getUnknownLoc();
    LLVM::GlobalOp global;
    {
      OpBuilder::InsertionGuard guard(b);
      ModuleOp m =
          b.getInsertionBlock()->getParent()->getParentOfType<ModuleOp>();
      b.setInsertionPointToStart(m.getBody());

      SmallVector<char> strVec(formatStr.begin(), formatStr.end());
      strVec.push_back(0);

      auto name = llvm::formatv("_arc_str_{0}", cache.size()).str();
      auto globalType = LLVM::LLVMArrayType::get(b.getI8Type(), strVec.size());
      global = LLVM::GlobalOp::create(b, loc, globalType, /*isConstant=*/true,
                                      LLVM::Linkage::Internal,
                                      /*name=*/name, b.getStringAttr(strVec),
                                      /*alignment=*/0);
    }

    cache[formatStr] = global;
    return LLVM::AddressOfOp::create(b, loc, global);
  }

private:
  llvm::StringMap<LLVM::GlobalOp> cache;
};

FailureOr<LLVM::CallOp> emitPrintfCall(OpBuilder &builder, Location loc,
                                       StringCache &cache, StringRef formatStr,
                                       ValueRange args) {
  ModuleOp moduleOp =
      builder.getInsertionBlock()->getParent()->getParentOfType<ModuleOp>();
  // Lookup or create printf function symbol.
  MLIRContext *ctx = builder.getContext();
  auto printfFunc = LLVM::lookupOrCreateFn(builder, moduleOp, "printf",
                                           LLVM::LLVMPointerType::get(ctx),
                                           LLVM::LLVMVoidType::get(ctx), true);
  if (failed(printfFunc))
    return printfFunc;

  Value formatStrPtr = cache.getOrCreate(builder, formatStr);
  SmallVector<Value> argsVec(1, formatStrPtr);
  argsVec.append(args.begin(), args.end());
  return LLVM::CallOp::create(builder, loc, printfFunc.value(), argsVec);
}

/// Lowers SimEmitValueOp to a printf call. The integer will be printed in its
/// entirety if it is of size up to size_t, and explicitly truncated otherwise.
/// This pattern will mutate the global module.
struct SimEmitValueOpLowering
    : public OpConversionPattern<arc::SimEmitValueOp> {
  SimEmitValueOpLowering(const TypeConverter &typeConverter,
                         MLIRContext *context, StringCache &formatStringCache)
      : OpConversionPattern(typeConverter, context),
        formatStringCache(formatStringCache) {}

  LogicalResult
  matchAndRewrite(arc::SimEmitValueOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto valueType = dyn_cast<IntegerType>(adaptor.getValue().getType());
    if (!valueType)
      return failure();

    Location loc = op.getLoc();

    ModuleOp moduleOp = op->getParentOfType<ModuleOp>();
    if (!moduleOp)
      return failure();

    SmallVector<Value> printfVariadicArgs;
    SmallString<16> printfFormatStr;
    int remainingBits = valueType.getWidth();
    Value value = adaptor.getValue();

    // Assumes the target platform uses 64bit for long long ints (%llx
    // formatter).
    constexpr llvm::StringRef intFormatter = "llx";
    auto intType = IntegerType::get(getContext(), 64);
    Value shiftValue = LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(valueType, intType.getWidth()));

    if (valueType.getWidth() < intType.getWidth()) {
      int width = llvm::divideCeil(valueType.getWidth(), 4);
      printfFormatStr = llvm::formatv("%0{0}{1}", width, intFormatter);
      printfVariadicArgs.push_back(
          LLVM::ZExtOp::create(rewriter, loc, intType, value));
    } else {
      // Process the value in 64 bit chunks, starting from the least significant
      // bits. Since we append chunks in low-to-high order, we reverse the
      // vector to print them in the correct high-to-low order.
      int otherChunkWidth = intType.getWidth() / 4;
      int firstChunkWidth =
          llvm::divideCeil(valueType.getWidth() % intType.getWidth(), 4);
      if (firstChunkWidth == 0) { // print the full 64-bit hex or a subset.
        firstChunkWidth = otherChunkWidth;
      }

      std::string firstChunkFormat =
          llvm::formatv("%0{0}{1}", firstChunkWidth, intFormatter);
      std::string otherChunkFormat =
          llvm::formatv("%0{0}{1}", otherChunkWidth, intFormatter);

      for (int i = 0; remainingBits > 0; ++i) {
        // Append 64-bit chunks to the printf arguments, in low-to-high
        // order. The integer is printed in hex format with zero padding.
        printfVariadicArgs.push_back(
            LLVM::TruncOp::create(rewriter, loc, intType, value));

        // Zero-padded format specifier for fixed width, e.g. %01llx for 4 bits.
        printfFormatStr.append(i == 0 ? firstChunkFormat : otherChunkFormat);

        value =
            LLVM::LShrOp::create(rewriter, loc, value, shiftValue).getResult();
        remainingBits -= intType.getWidth();
      }
    }

    std::reverse(printfVariadicArgs.begin(), printfVariadicArgs.end());

    SmallString<16> formatStr = adaptor.getValueName();
    formatStr.append(" = ");
    formatStr.append(printfFormatStr);
    formatStr.append("\n");

    auto callOp = emitPrintfCall(rewriter, op->getLoc(), formatStringCache,
                                 formatStr, printfVariadicArgs);
    if (failed(callOp))
      return failure();
    rewriter.replaceOp(op, *callOp);

    return success();
  }

  StringCache &formatStringCache;
};

//===----------------------------------------------------------------------===//
// `sim` dialect lowerings
//===----------------------------------------------------------------------===//

// Helper struct to hold the format string and arguments for arcRuntimeFormat.
struct FormatInfo {
  SmallVector<FmtDescriptor> descriptors;
  SmallVector<Value> args;
};

// Copies the given integer value into an alloca, returning a pointer to it.
//
// The alloca is rounded up to a 64-bit boundary and is written as little-endian
// words of size 64-bits, to be compatible with the constructor of APInt.
static Value reg2mem(ConversionPatternRewriter &rewriter, Location loc,
                     Value value) {
  // Round up the type size to a 64-bit boundary.
  int64_t origBitwidth = cast<IntegerType>(value.getType()).getWidth();
  int64_t bitwidth = llvm::divideCeil(origBitwidth, 64) * 64;
  int64_t numWords = bitwidth / 64;

  // Create an alloca for the rounded up type.
  LLVM::ConstantOp alloca_size =
      LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(), numWords);
  auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  auto allocaOp = LLVM::AllocaOp::create(rewriter, loc, ptrType,
                                         rewriter.getI64Type(), alloca_size);
  LLVM::LifetimeStartOp::create(rewriter, loc, allocaOp);

  // Copy `value` into the alloca, 64-bits at a time from the least significant
  // bits first.
  for (int64_t wordIdx = 0; wordIdx < numWords; ++wordIdx) {
    Value cst = LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerType(origBitwidth), wordIdx * 64);
    Value v = LLVM::LShrOp::create(rewriter, loc, value, cst);
    if (origBitwidth > 64) {
      v = LLVM::TruncOp::create(rewriter, loc, rewriter.getI64Type(), v);
    } else if (origBitwidth < 64) {
      v = LLVM::ZExtOp::create(rewriter, loc, rewriter.getI64Type(), v);
    }
    Value gep = LLVM::GEPOp::create(rewriter, loc, ptrType,
                                    rewriter.getI64Type(), allocaOp, {wordIdx});
    LLVM::StoreOp::create(rewriter, loc, v, gep);
  }

  return allocaOp;
}

// Statically folds a value of type sim::FormatStringType to a FormatInfo.
static FailureOr<FormatInfo>
foldFormatString(ConversionPatternRewriter &rewriter, Value fstringValue,
                 StringCache &cache) {
  Operation *op = fstringValue.getDefiningOp();
  return llvm::TypeSwitch<Operation *, FailureOr<FormatInfo>>(op)
      .Case<sim::FormatCharOp>(
          [&](sim::FormatCharOp op) -> FailureOr<FormatInfo> {
            FmtDescriptor d = FmtDescriptor::createChar();
            return FormatInfo{{d}, {op.getValue()}};
          })
      .Case<sim::FormatDecOp>([&](sim::FormatDecOp op)
                                  -> FailureOr<FormatInfo> {
        FmtDescriptor d = FmtDescriptor::createInt(
            op.getValue().getType().getWidth(), 10, op.getIsLeftAligned(),
            op.getSpecifierWidth().value_or(-1), op.getPaddingChar(), false,
            op.getIsSigned());
        return FormatInfo{{d}, {reg2mem(rewriter, op.getLoc(), op.getValue())}};
      })
      .Case<sim::FormatHexOp>([&](sim::FormatHexOp op)
                                  -> FailureOr<FormatInfo> {
        FmtDescriptor d = FmtDescriptor::createInt(
            op.getValue().getType().getWidth(), 16, op.getIsLeftAligned(),
            op.getSpecifierWidth().value_or(-1), op.getPaddingChar(),
            op.getIsHexUppercase(), false);
        return FormatInfo{{d}, {reg2mem(rewriter, op.getLoc(), op.getValue())}};
      })
      .Case<sim::FormatOctOp>([&](sim::FormatOctOp op)
                                  -> FailureOr<FormatInfo> {
        FmtDescriptor d = FmtDescriptor::createInt(
            op.getValue().getType().getWidth(), 8, op.getIsLeftAligned(),
            op.getSpecifierWidth().value_or(-1), op.getPaddingChar(), false,
            false);
        return FormatInfo{{d}, {reg2mem(rewriter, op.getLoc(), op.getValue())}};
      })
      .Case<sim::FormatBinOp>([&](sim::FormatBinOp op)
                                  -> FailureOr<FormatInfo> {
        FmtDescriptor d = FmtDescriptor::createInt(
            op.getValue().getType().getWidth(), 2, op.getIsLeftAligned(),
            op.getSpecifierWidth().value_or(-1), op.getPaddingChar(), false,
            false);
        return FormatInfo{{d}, {reg2mem(rewriter, op.getLoc(), op.getValue())}};
      })
      .Case<sim::FormatLiteralOp>(
          [&](sim::FormatLiteralOp op) -> FailureOr<FormatInfo> {
            if (op.getLiteral().size() < 8 &&
                op.getLiteral().find('\0') == StringRef::npos) {
              // We can use the small string optimization.
              FmtDescriptor d =
                  FmtDescriptor::createSmallLiteral(op.getLiteral());
              return FormatInfo{{d}, {}};
            }
            FmtDescriptor d =
                FmtDescriptor::createLiteral(op.getLiteral().size());
            Value value = cache.getOrCreate(rewriter, op.getLiteral());
            return FormatInfo{{d}, {value}};
          })
      .Case<sim::FormatStringConcatOp>(
          [&](sim::FormatStringConcatOp op) -> FailureOr<FormatInfo> {
            auto fmt = foldFormatString(rewriter, op.getInputs()[0], cache);
            if (failed(fmt))
              return failure();
            for (auto input : op.getInputs().drop_front()) {
              auto next = foldFormatString(rewriter, input, cache);
              if (failed(next))
                return failure();
              fmt->descriptors.append(next->descriptors);
              fmt->args.append(next->args);
            }
            return fmt;
          })
      .Default(
          [](Operation *op) -> FailureOr<FormatInfo> { return failure(); });
}

FailureOr<LLVM::CallOp> emitFmtCall(OpBuilder &builder, Location loc,
                                    StringCache &stringCache,
                                    ArrayRef<FmtDescriptor> descriptors,
                                    ValueRange args, Value stream = {}) {
  ModuleOp moduleOp =
      builder.getInsertionBlock()->getParent()->getParentOfType<ModuleOp>();
  MLIRContext *ctx = builder.getContext();
  auto ptrType = LLVM::LLVMPointerType::get(ctx);
  SmallVector<Type, 2> paramTypes;
  StringRef symbolName = runtime::APICallbacks::symNameFormat;
  if (stream) {
    symbolName = runtime::APICallbacks::symNameFormatToStream;
    paramTypes.push_back(ptrType);
  }
  paramTypes.push_back(ptrType);

  auto func = LLVM::lookupOrCreateFn(builder, moduleOp, symbolName, paramTypes,
                                     LLVM::LLVMVoidType::get(ctx), true);
  if (failed(func))
    return func;

  StringRef rawDescriptors(reinterpret_cast<const char *>(descriptors.data()),
                           descriptors.size() * sizeof(FmtDescriptor));
  Value fmtPtr = stringCache.getOrCreate(builder, rawDescriptors);

  SmallVector<Value> argsVec;
  if (stream)
    argsVec.push_back(stream);
  argsVec.push_back(fmtPtr);
  argsVec.append(args.begin(), args.end());
  auto result = LLVM::CallOp::create(builder, loc, func.value(), argsVec);

  for (Value arg : args) {
    Operation *definingOp = arg.getDefiningOp();
    if (auto alloca = dyn_cast_if_present<LLVM::AllocaOp>(definingOp)) {
      LLVM::LifetimeEndOp::create(builder, loc, arg);
    }
  }

  return result;
}

template <typename SourceOp>
struct SimStreamOpLowering : public OpConversionPattern<SourceOp> {
  SimStreamOpLowering(const TypeConverter &typeConverter, MLIRContext *context,
                      StringRef symbolName)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        symbolName(symbolName) {}

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ModuleOp moduleOp = op->template getParentOfType<ModuleOp>();
    if (!moduleOp)
      return failure();

    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func =
        LLVM::lookupOrCreateFn(rewriter, moduleOp, symbolName, {}, ptrType);
    if (failed(func))
      return failure();

    auto call =
        LLVM::CallOp::create(rewriter, op.getLoc(), func.value(), ValueRange{});
    rewriter.replaceOp(op, call.getResults());
    return success();
  }

  StringRef symbolName;
};

struct SimPrintFormattedProcOpLowering
    : public OpConversionPattern<sim::PrintFormattedProcOp> {
  SimPrintFormattedProcOpLowering(const TypeConverter &typeConverter,
                                  MLIRContext *context,
                                  StringCache &stringCache)
      : OpConversionPattern<sim::PrintFormattedProcOp>(typeConverter, context),
        stringCache(stringCache) {}

  LogicalResult
  matchAndRewrite(sim::PrintFormattedProcOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto formatInfo = foldFormatString(rewriter, op.getInput(), stringCache);
    if (failed(formatInfo))
      return rewriter.notifyMatchFailure(op, "unsupported format string");

    // Add the end descriptor.
    formatInfo->descriptors.push_back(FmtDescriptor());

    auto result =
        emitFmtCall(rewriter, op.getLoc(), stringCache, formatInfo->descriptors,
                    formatInfo->args, adaptor.getStream());
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, result.value());

    return success();
  }

  StringCache &stringCache;
};

struct TerminateOpLowering : public OpConversionPattern<arc::TerminateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::TerminateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();

    auto i8Type = rewriter.getI8Type();
    Value flagPtr = createContextGEP(rewriter, loc, adaptor.getArcContext(),
                                     arc::kTerminateFlagOffset);

    uint8_t statusCode = op.getSuccess() ? 1 : 2;
    Value codeVal = LLVM::ConstantOp::create(
        rewriter, loc, i8Type, rewriter.getI8IntegerAttr(statusCode));

    LLVM::StoreOp::create(rewriter, loc, codeVal, flagPtr);

    rewriter.eraseOp(op);
    return success();
  }
};

// Loads the next wakeup time (i64 femtoseconds) from the model's context at
// `kNextWakeupOffset`.
struct GetNextWakeupOpLowering
    : public OpConversionPattern<arc::GetNextWakeupOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::GetNextWakeupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    Value slotPtr = LLVM::GEPOp::create(
        rewriter, loc, ptrType, rewriter.getI8Type(), adaptor.getArcContext(),
        ArrayRef<LLVM::GEPArg>{arc::kNextWakeupOffset});
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, rewriter.getI64Type(),
                                              slotPtr);
    return success();
  }
};

// Stores the next wakeup time (i64 femtoseconds) to the model's context at
// `kNextWakeupOffset`.
struct SetNextWakeupOpLowering
    : public OpConversionPattern<arc::SetNextWakeupOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::SetNextWakeupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    Value slotPtr = LLVM::GEPOp::create(
        rewriter, loc, ptrType, rewriter.getI8Type(), adaptor.getArcContext(),
        ArrayRef<LLVM::GEPArg>{arc::kNextWakeupOffset});
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getTime(), slotPtr);
    return success();
  }
};

} // namespace

static LogicalResult convert(arc::ExecuteOp op, arc::ExecuteOp::Adaptor adaptor,
                             ConversionPatternRewriter &rewriter,
                             const TypeConverter &converter) {
  // Convert the argument types in the body blocks.
  if (failed(rewriter.convertRegionTypes(&op.getBody(), converter)))
    return failure();

  // Split the block at the current insertion point such that we can branch into
  // the `arc.execute` body region, and have `arc.output` branch back to the
  // point after the `arc.execute`.
  auto *blockBefore = rewriter.getInsertionBlock();
  auto *blockAfter =
      rewriter.splitBlock(blockBefore, rewriter.getInsertionPoint());

  // Branch to the entry block.
  rewriter.setInsertionPointToEnd(blockBefore);
  mlir::cf::BranchOp::create(rewriter, op.getLoc(), &op.getBody().front(),
                             adaptor.getInputs());

  // Make all `arc.output` terminators branch to the block after the
  // `arc.execute` op.
  for (auto &block : op.getBody()) {
    auto outputOp = dyn_cast<arc::OutputOp>(block.getTerminator());
    if (!outputOp)
      continue;
    rewriter.setInsertionPointToEnd(&block);
    rewriter.replaceOpWithNewOp<mlir::cf::BranchOp>(outputOp, blockAfter,
                                                    outputOp.getOperands());
  }

  // Inline the body region between the before and after blocks.
  rewriter.inlineRegionBefore(op.getBody(), blockAfter);

  // Add arguments to the block after the `arc.execute`, replace the op's
  // results with the arguments, then perform block signature conversion.
  SmallVector<Value> args;
  args.reserve(op.getNumResults());
  for (auto result : op.getResults())
    args.push_back(blockAfter->addArgument(result.getType(), result.getLoc()));
  rewriter.replaceOp(op, args);
  auto conversion = converter.convertBlockSignature(blockAfter);
  if (!conversion)
    return failure();
  rewriter.applySignatureConversion(blockAfter, *conversion, &converter);
  return success();
}

//===----------------------------------------------------------------------===//
// Runtime Implementation
//===----------------------------------------------------------------------===//

template <typename T, typename = std::enable_if_t<std::is_integral<T>::value>>
static LLVM::GlobalOp
buildGlobalConstantIntArray(OpBuilder &builder, Location loc, Twine symName,
                            SmallVectorImpl<T> &data,
                            unsigned alignment = alignof(T)) {
  auto intType = builder.getIntegerType(8 * sizeof(T));
  Attribute denseAttr = mlir::DenseElementsAttr::get(
      mlir::RankedTensorType::get({(int64_t)data.size()}, intType),
      llvm::ArrayRef(data));
  auto globalOp = LLVM::GlobalOp::create(
      builder, loc, LLVM::LLVMArrayType::get(intType, data.size()),
      /*isConstant=*/true, LLVM::Linkage::Internal,
      builder.getStringAttr(symName), denseAttr);
  globalOp.setAlignmentAttr(builder.getI64IntegerAttr(alignment));
  return globalOp;
}

// Construct a raw constant byte array from a vector of struct values
template <typename T>
static LLVM::GlobalOp
buildGlobalConstantRuntimeStructArray(OpBuilder &builder, Location loc,
                                      Twine symName,
                                      SmallVectorImpl<T> &array) {
  assert(!array.empty());
  static_assert(std::is_standard_layout<T>(),
                "Runtime struct must have standard layout");
  int64_t numBytes = sizeof(T) * array.size();
  Attribute denseAttr = mlir::DenseElementsAttr::get(
      mlir::RankedTensorType::get({numBytes}, builder.getI8Type()),
      llvm::ArrayRef(reinterpret_cast<uint8_t *>(array.data()), numBytes));
  auto globalOp = LLVM::GlobalOp::create(
      builder, loc, LLVM::LLVMArrayType::get(builder.getI8Type(), numBytes),
      /*isConstant=*/true, LLVM::Linkage::Internal,
      builder.getStringAttr(symName), denseAttr, alignof(T));
  return globalOp;
}

struct RuntimeModelOpLowering
    : public OpConversionPattern<arc::RuntimeModelOp> {
  using OpConversionPattern::OpConversionPattern;

  static constexpr uint64_t runtimeApiVersion = ARC_RUNTIME_API_VERSION;

  // Build the constant ArcModelTraceInfo struct and its members
  LLVM::GlobalOp
  buildTraceInfoStruct(arc::RuntimeModelOp &op,
                       ConversionPatternRewriter &rewriter) const {
    if (!op.getTraceTaps().has_value() || op.getTraceTaps()->empty())
      return {};
    // Construct the array of tap names/aliases
    SmallVector<char> namesArray;
    SmallVector<ArcTraceTap> tapArray;
    tapArray.reserve(op.getTraceTaps()->size());
    for (auto attr : op.getTraceTapsAttr()) {
      auto tap = cast<TraceTapAttr>(attr);
      assert(!tap.getNames().empty() &&
             "Expected trace tap to have at least one name");
      for (auto alias : tap.getNames()) {
        auto aliasStr = cast<StringAttr>(alias);
        namesArray.append(aliasStr.begin(), aliasStr.end());
        namesArray.push_back('\0');
      }
      ArcTraceTap tapStruct;
      tapStruct.stateOffset = tap.getStateOffset();
      tapStruct.nameOffset = namesArray.size() - 1;
      tapStruct.typeBits = tap.getSigType().getValue().getIntOrFloatBitWidth();
      tapStruct.reserved = 0;
      tapArray.emplace_back(tapStruct);
    }
    auto ptrTy = LLVM::LLVMPointerType::get(getContext());
    auto namesGlobal = buildGlobalConstantIntArray(
        rewriter, op.getLoc(), "_arc_tap_names_" + op.getModelName(),
        namesArray);
    auto traceTapsArrayGlobal = buildGlobalConstantRuntimeStructArray(
        rewriter, op.getLoc(), "_arc_trace_taps_" + op.getModelName(),
        tapArray);

    //
    //  struct ArcModelTraceInfo {
    //    uint64_t numTraceTaps;
    //    struct ArcTraceTap *traceTaps;
    //    const char *traceTapNames;
    //    uint64_t traceBufferCapacity;
    //  };
    //
    auto traceInfoStructType = LLVM::LLVMStructType::getLiteral(
        getContext(),
        {rewriter.getI64Type(), ptrTy, ptrTy, rewriter.getI64Type()});
    static_assert(sizeof(ArcModelTraceInfo) == 32 &&
                  "Unexpected size of ArcModelTraceInfo struct");

    auto globalSymName =
        rewriter.getStringAttr("_arc_trace_info_" + op.getModelName());
    auto traceInfoGlobalOp = LLVM::GlobalOp::create(
        rewriter, op.getLoc(), traceInfoStructType,
        /*isConstant=*/false, LLVM::Linkage::Internal, globalSymName,
        Attribute{}, alignof(ArcModelTraceInfo));
    OpBuilder::InsertionGuard g(rewriter);

    // Struct Initializer
    Region &initRegion = traceInfoGlobalOp.getInitializerRegion();
    Block *initBlock = rewriter.createBlock(&initRegion);
    rewriter.setInsertionPointToStart(initBlock);

    auto numTraceTapsCst = LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI64IntegerAttr(tapArray.size()));
    auto traceTapArrayAddr =
        LLVM::AddressOfOp::create(rewriter, op.getLoc(), traceTapsArrayGlobal);
    auto tapNameArrayAddr =
        LLVM::AddressOfOp::create(rewriter, op.getLoc(), namesGlobal);
    auto bufferCapacityCst = LLVM::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(runtime::defaultTraceBufferCapacity));

    Value initStruct =
        LLVM::PoisonOp::create(rewriter, op.getLoc(), traceInfoStructType);

    // Field: uint64_t numTraceTaps
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    numTraceTapsCst, ArrayRef<int64_t>{0});
    static_assert(offsetof(ArcModelTraceInfo, numTraceTaps) == 0,
                  "Unexpected offset of field numTraceTaps");
    // Field: struct ArcTraceTap *traceTaps
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    traceTapArrayAddr, ArrayRef<int64_t>{1});
    static_assert(offsetof(ArcModelTraceInfo, traceTaps) == 8,
                  "Unexpected offset of field traceTaps");
    // Field: const char *traceTapNames
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    tapNameArrayAddr, ArrayRef<int64_t>{2});
    static_assert(offsetof(ArcModelTraceInfo, traceTapNames) == 16,
                  "Unexpected offset of field traceTapNames");
    // Field: uint64_t traceBufferCapacity
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    bufferCapacityCst, ArrayRef<int64_t>{3});
    static_assert(offsetof(ArcModelTraceInfo, traceBufferCapacity) == 24,
                  "Unexpected offset of field traceBufferCapacity");
    LLVM::ReturnOp::create(rewriter, op.getLoc(), initStruct);

    return traceInfoGlobalOp;
  }

  // Create a global LLVM struct containing the RuntimeModel metadata
  LogicalResult
  matchAndRewrite(arc::RuntimeModelOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {

    auto ptrTy = LLVM::LLVMPointerType::get(getContext());
    auto modelInfoStructType = LLVM::LLVMStructType::getLiteral(
        getContext(),
        {rewriter.getI64Type(), rewriter.getI64Type(), ptrTy, ptrTy});
    static_assert(sizeof(ArcRuntimeModelInfo) == 32 &&
                  "Unexpected size of ArcRuntimeModelInfo struct");

    rewriter.setInsertionPoint(op);
    auto traceInfoGlobal = buildTraceInfoStruct(op, rewriter);

    // Construct the Model Name String GlobalOp
    SmallVector<char, 16> modNameArray(op.getModelName().begin(),
                                       op.getModelName().end());
    modNameArray.push_back('\0');
    auto nameGlobalType =
        LLVM::LLVMArrayType::get(rewriter.getI8Type(), modNameArray.size());
    auto globalSymName =
        rewriter.getStringAttr("_arc_mod_name_" + op.getModelName());
    auto nameGlobal = LLVM::GlobalOp::create(
        rewriter, op.getLoc(), nameGlobalType, /*isConstant=*/true,
        LLVM::Linkage::Internal,
        /*name=*/globalSymName, rewriter.getStringAttr(modNameArray),
        /*alignment=*/0);

    // Construct the Model Info Struct GlobalOp
    // Note: The struct is supposed to be constant at runtime, but contains the
    // relocatable address of another symbol, so it should not be placed in the
    // "rodata" section.
    auto modInfoGlobalOp =
        LLVM::GlobalOp::create(rewriter, op.getLoc(), modelInfoStructType,
                               /*isConstant=*/false, LLVM::Linkage::External,
                               op.getSymName(), Attribute{});

    // Struct Initializer
    Region &initRegion = modInfoGlobalOp.getInitializerRegion();
    Block *initBlock = rewriter.createBlock(&initRegion);
    rewriter.setInsertionPointToStart(initBlock);
    auto apiVersionCst = LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI64IntegerAttr(runtimeApiVersion));
    auto numStateBytesCst = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                                     op.getNumStateBytesAttr());
    auto nameAddr =
        LLVM::AddressOfOp::create(rewriter, op.getLoc(), nameGlobal);
    Value traceInfoPtr;
    if (traceInfoGlobal)
      traceInfoPtr =
          LLVM::AddressOfOp::create(rewriter, op.getLoc(), traceInfoGlobal);
    else
      traceInfoPtr = LLVM::ZeroOp::create(rewriter, op.getLoc(), ptrTy);

    Value initStruct =
        LLVM::PoisonOp::create(rewriter, op.getLoc(), modelInfoStructType);

    // Field: uint64_t apiVersion
    initStruct = LLVM::InsertValueOp::create(
        rewriter, op.getLoc(), initStruct, apiVersionCst, ArrayRef<int64_t>{0});
    static_assert(offsetof(ArcRuntimeModelInfo, apiVersion) == 0,
                  "Unexpected offset of field apiVersion");
    // Field: uint64_t numStateBytes
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    numStateBytesCst, ArrayRef<int64_t>{1});
    static_assert(offsetof(ArcRuntimeModelInfo, numStateBytes) == 8,
                  "Unexpected offset of field numStateBytes");
    // Field: const char *modelName
    initStruct = LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                             nameAddr, ArrayRef<int64_t>{2});
    static_assert(offsetof(ArcRuntimeModelInfo, modelName) == 16,
                  "Unexpected offset of field modelName");
    // Field: struct ArcModelTraceInfo *traceInfo
    initStruct = LLVM::InsertValueOp::create(
        rewriter, op.getLoc(), initStruct, traceInfoPtr, ArrayRef<int64_t>{3});
    static_assert(offsetof(ArcRuntimeModelInfo, traceInfo) == 24,
                  "Unexpected offset of field traceInfo");

    LLVM::ReturnOp::create(rewriter, op.getLoc(), initStruct);

    rewriter.replaceOp(op, modInfoGlobalOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ArrayRef patterns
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
    rewriter.replaceOp(op, loadValue(rewriter, op.getLoc(), adaptor.getRef(),
                                     op.getType(), *getTypeConverter(),
                                     dataLayout));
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

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {
struct LowerArcToLLVMPass
    : public circt::impl::LowerArcToLLVMBase<LowerArcToLLVMPass> {
  void runOnOperation() override;
};
} // namespace

void LowerArcToLLVMPass::runOnOperation() {
  ArcDataLayout dataLayout(getOperation());

  // Add `dereferenceable(<N>)` attributes to all function arguments that take
  // references.
  for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
    for (int i = 0, e = func.getNumArguments(); i != e; ++i) {
      if (auto refType = dyn_cast<RefType>(func.getArgumentTypes()[i])) {
        size_t byteWidth = *dataLayout.getTypeSize(refType.getType());
        Builder builder(&getContext());
        func.setArgAttr(i, LLVM::LLVMDialect::getDereferenceableAttrName(),
                        builder.getI64IntegerAttr(byteWidth));
      }
    }
  }

  // Collect the symbols in the root op such that the HW-to-LLVM lowering can
  // create LLVM globals with non-colliding names.
  Namespace globals;
  SymbolCache cache;
  cache.addDefinitions(getOperation());
  globals.add(cache);

  // Setup the conversion target. Explicitly mark `scf.yield` legal since it
  // does not have a conversion itself, which would cause it to fail
  // legalization and for the conversion to abort. (It relies on its parent op's
  // conversion to remove it.)
  LLVMConversionTarget target(getContext());
  target.addLegalOp<mlir::ModuleOp>();
  target.addLegalOp<scf::YieldOp>(); // quirk of SCF dialect conversion

  // Mark sim::Format*Op as legal. These are not converted to LLVM, but the
  // lowering of sim::PrintFormattedOp walks them to build up its format string.
  // They are all marked Pure so are removed after the conversion.
  target.addLegalOp<sim::FormatLiteralOp, sim::FormatDecOp, sim::FormatHexOp,
                    sim::FormatBinOp, sim::FormatOctOp, sim::FormatCharOp,
                    sim::FormatStringConcatOp>();

  // Setup the arc dialect type conversion.
  LLVMTypeConverter converter(&getContext());
  converter.addConversion([&](seq::ClockType type) {
    return IntegerType::get(type.getContext(), 1);
  });
  converter.addConversion([&](ContextType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](MemoryType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](StateType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](SimModelInstanceType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](sim::FormatStringType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](sim::OutputStreamType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](llhd::TimeType type) {
    // LLHD time is represented as i64 femtoseconds.
    return IntegerType::get(type.getContext(), 64);
  });
  converter.addConversion([&](RefType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });

  // Convert an UnrealizedConversionCastOp from !arc.ref<!hw.array<T>> to
  // !llvm.array<T>. These are inserted by the InsertRuntime pass.
  target.addDynamicallyLegalOp<UnrealizedConversionCastOp>([&](Operation *op) {
    Type src = op->getOperand(0).getType();
    Type dst = op->getResult(0).getType();
    bool needsConvert = isa<RefType>(src) && isa<LLVM::LLVMArrayType>(dst);
    return !needsConvert;
  });

  // Setup the conversion patterns.
  ConversionPatternSet patterns(&getContext(), converter);

  // MLIR patterns.
  populateSCFToControlFlowConversionPatterns(patterns);
  populateFuncToLLVMConversionPatterns(converter, patterns);
  cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
  arith::populateArithToLLVMConversionPatterns(converter, patterns);
  index::populateIndexToLLVMConversionPatterns(converter, patterns);
  ub::populateUBToLLVMConversionPatterns(converter, patterns);
  populateAnyFunctionOpInterfaceTypeConversionPattern(patterns, converter);

  // CIRCT patterns.
  DataLayout layout = DataLayout::closest(getOperation());
  DenseMap<std::pair<Type, ArrayAttr>, LLVM::GlobalOp> constAggregateGlobalsMap;
  populateHWToLLVMTypeConversions(converter, layout);
  std::optional<HWToLLVMArraySpillCache> spillCacheOpt =
      HWToLLVMArraySpillCache();
  {
    OpBuilder spillBuilder(getOperation());
    spillCacheOpt->spillNonHWOps(spillBuilder, converter, getOperation());
  }
  populateHWToLLVMConversionPatterns(converter, patterns, globals,
                                     constAggregateGlobalsMap, spillCacheOpt);

  populateCombToArithConversionPatterns(converter, patterns);
  populateCombToLLVMConversionPatterns(converter, patterns);

  // Arc patterns.
  // clang-format off
  patterns.add<
    AllocStateLikeOpLowering<arc::AllocMemoryOp>,
    AllocStateLikeOpLowering<arc::AllocStateOp>,
    AllocStateLikeOpLowering<arc::RootInputOp>,
    AllocStateLikeOpLowering<arc::RootOutputOp>,
    AsContextOpLowering,
    ClockGateOpLowering,
    ClockInvOpLowering,
    ConstantTimeOpLowering,
    CurrentTimeOpLowering,
    GetNextWakeupOpLowering,
    IntToTimeOpLowering,
    ModelOpLowering,
    ReplaceOpWithInputPattern<seq::ToClockOp>,
    ReplaceOpWithInputPattern<seq::FromClockOp>,
    RuntimeModelOpLowering,
    SeqConstClockLowering,
    SetNextWakeupOpLowering,
    SimSetTimeOpLowering,
    RefFromStateOpLowering,
    RefGetGlobalOpLowering,
    RefKindCastOpLowering,
    StateReadOpLowering,
    ContextStateOffsetOpLowering,
    StateWriteOpLowering,
    TerminateOpLowering,
    TimeToIntOpLowering,
    ZeroCountOpLowering
  >(converter, &getContext());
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
  patterns.add<ExecuteOp>(convert);

  StringCache stringCache;
  patterns.add<SimEmitValueOpLowering, SimPrintFormattedProcOpLowering>(
      converter, &getContext(), stringCache);
  patterns.add<SimStreamOpLowering<sim::StdoutStreamOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameGetStdoutStream);
  patterns.add<SimStreamOpLowering<sim::StderrStreamOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameGetStderrStream);

  auto &modelInfo = getAnalysis<ModelInfoAnalysis>();
  llvm::DenseMap<StringRef, ModelInfoMap> modelMap(modelInfo.infoMap.size());
  for (auto &[_, modelInfo] : modelInfo.infoMap) {
    llvm::DenseMap<StringRef, StateInfo> states(modelInfo.states.size());
    for (StateInfo &stateInfo : modelInfo.states)
      states.insert({stateInfo.name, stateInfo});
    modelMap.insert(
        {modelInfo.name,
         ModelInfoMap{modelInfo.numStateBytes, std::move(states),
                      modelInfo.initialFnSym, modelInfo.finalFnSym}});
  }

  patterns.add<SimInstantiateOpLowering, SimSetInputOpLowering,
               SimGetPortOpLowering, SimStepOpLowering>(
      converter, &getContext(), modelMap);

  // Apply the conversion.
  ConversionConfig config;
  config.allowPatternRollback = false;
  if (failed(applyFullConversion(getOperation(), target, std::move(patterns),
                                 config)))
    signalPassFailure();
}

std::unique_ptr<OperationPass<ModuleOp>> circt::createLowerArcToLLVMPass() {
  return std::make_unique<LowerArcToLLVMPass>();
}

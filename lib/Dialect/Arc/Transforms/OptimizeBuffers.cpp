//===- OptimizeBuffers.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass removes buffers and copies left behind by the lowering of aggregate
// values to buffers.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "arc-optimize-buffers"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_OPTIMIZEBUFFERS
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;

namespace {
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

struct OptimizeBuffersPass
    : public arc::impl::OptimizeBuffersBase<OptimizeBuffersPass> {
  void runOnOperation() override;
};
} // namespace

void OptimizeBuffersPass::runOnOperation() {
  RewritePatternSet patterns(&getContext());
  patterns.add<OptimizeReturnOfAlloc>(&getContext());
  if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
    return signalPassFailure();
}

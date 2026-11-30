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

#include "circt/Dialect/Arc/ArcAttributes.h"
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
/// Identifies a function that fills one of its sret buffers by copying a
/// freshly allocated buffer into it right before returning. Replaces the
/// allocated buffer with the sret buffer and removes the copy.
///
/// The sret buffer is not read before the copy and does not alias any other
/// argument, so writing to it early does not change the function's behavior.
struct OptimizeReturnOfAlloc : public OpRewritePattern<func::ReturnOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(func::ReturnOp op,
                                PatternRewriter &rewriter) const override {
    auto func = dyn_cast<func::FuncOp>(op->getParentOp());
    if (!func)
      return failure();
    bool changed = false;

    // The copies into the sret buffers immediately precede the return.
    for (Operation *prev = op->getPrevNode(); prev;) {
      auto copy = dyn_cast<RefCopyOp>(prev);
      if (!copy)
        break;
      prev = prev->getPrevNode();

      // The destination must be an sret buffer only used by the copy, and the
      // source must be a buffer allocated in the same block.
      auto arg = dyn_cast<BlockArgument>(copy.getDest());
      if (!arg || arg.getOwner() != op->getBlock() ||
          !func.getArgAttr(arg.getArgNumber(), kSRetAttrName) ||
          !arg.hasOneUse())
        continue;
      // Aggregate values are casts of the buffers they were built in.
      Value source = copy.getSource();
      if (auto cast = source.getDefiningOp<RefKindCastOp>())
        source = cast.getInput();
      auto alloc = source.getDefiningOp<RefAllocOp>();
      if (!alloc || alloc->getBlock() != op->getBlock())
        continue;

      rewriter.replaceAllUsesWith(alloc, arg);
      rewriter.eraseOp(copy);
      rewriter.eraseOp(alloc);
      changed = true;
    }
    return success(changed);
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

//===- AllocateState.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcDataLayout.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "arc-allocate-state"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_ALLOCATESTATE
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {

struct AllocateStatePass
    : public arc::impl::AllocateStateBase<AllocateStatePass> {

  using AllocateStateBase::AllocateStateBase;

  void runOnOperation() override;
  LogicalResult allocate(ModelOp modelOp, ArcDataLayout &dataLayout);
  void tapNamedState(AllocStateOp allocOp, IntegerAttr offset);

  SmallVector<Attribute> traceTaps;
};
} // namespace

void AllocateStatePass::runOnOperation() {
  traceTaps.clear();
  ModelOp modelOp = getOperation();
  LLVM_DEBUG(llvm::dbgs() << "Allocating state in `" << modelOp.getName()
                          << "`\n");
  ArcDataLayout dataLayout(modelOp);
  if (failed(allocate(modelOp, dataLayout)))
    return signalPassFailure();
  if (!traceTaps.empty())
    modelOp.setTraceTapsAttr(ArrayAttr::get(modelOp.getContext(), traceTaps));
}

LogicalResult AllocateStatePass::allocate(ModelOp modelOp,
                                          ArcDataLayout &dataLayout) {
  // All allocations must be located in the model's body block. They are
  // scoped to the model and placed into the model's storage.
  Block *block = &modelOp.getBodyBlock();
  Value arcContext = block->getArgument(0);
  SmallVector<Operation *> ops;
  auto result = modelOp.walk([&](Operation *op) {
    if (!isa<AllocStateOp, RootInputOp, RootOutputOp, AllocMemoryOp>(op))
      return WalkResult::advance();
    if (op->getBlock() != block) {
      op->emitOpError("must be located in the body of the model");
      return WalkResult::interrupt();
    }
    ops.push_back(op);
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();

  // Helper function to allocate storage with the given alignment. Offsets are
  // relative to the beginning of the model state, which follows the
  // instance's context.
  unsigned currentByte = 0;
  auto allocBytes = [&](unsigned numBytes, unsigned alignment) {
    currentByte = llvm::alignTo(currentByte, alignment);
    unsigned offset = currentByte;
    currentByte += numBytes;
    return offset;
  };

  // Helper function to check that the storage can provide the required
  // alignment.
  auto checkAlignment = [&](Operation *op,
                            uint64_t alignment) -> LogicalResult {
    if (alignment <= ArcDataLayout::kMaxAlignment)
      return success();
    return op->emitOpError("requires an alignment of ")
           << alignment << " bytes, but state storage only guarantees "
           << ArcDataLayout::kMaxAlignment;
  };

  // Allocate storage for the operations.
  OpBuilder builder(modelOp);
  SmallVector<std::pair<Value, IntegerAttr>> gettersToCreate;
  for (auto *op : ops) {
    if (isa<AllocStateOp, RootInputOp, RootOutputOp>(op)) {
      auto result = op->getResult(0);
      auto valueType = cast<RefType>(result.getType()).getType();
      auto layout = dataLayout.getStateLayout(valueType);
      if (!layout)
        return op->emitOpError("cannot determine the memory layout of ")
               << valueType;
      if (failed(checkAlignment(op, layout->alignment)))
        return failure();
      auto offset = builder.getI32IntegerAttr(
          allocBytes(layout->size, layout->alignment));
      op->setAttr("offset", offset);
      gettersToCreate.emplace_back(result, offset);
      if (insertTraceTaps)
        if (auto allocStateOp = dyn_cast<AllocStateOp>(op))
          tapNamedState(allocStateOp, offset);
      continue;
    }

    auto memOp = cast<AllocMemoryOp>(op);
    auto memType = memOp.getType();
    auto wordType = memType.getWordType();
    auto stride = dataLayout.getMemoryStride(memType);
    auto alignment = dataLayout.getTypeAlignment(wordType);
    if (!stride || !alignment)
      return op->emitOpError("cannot determine the memory layout of ")
             << wordType;
    if (failed(checkAlignment(op, *alignment)))
      return failure();
    unsigned numBytes = memType.getNumWords() * *stride;
    auto offset = builder.getI32IntegerAttr(allocBytes(numBytes, *alignment));
    op->setAttr("offset", offset);
    op->setAttr("stride", builder.getI32IntegerAttr(*stride));
    gettersToCreate.emplace_back(memOp, offset);
  }

  // Replace every use of the allocated state with a local accessor.
  for (auto [result, offset] : gettersToCreate) {
    for (auto &use : llvm::make_early_inc_range(result.getUses())) {
      ImplicitLocOpBuilder builder(result.getLoc(), use.getOwner());
      use.set(ContextStateOffsetOp::create(builder, result.getType(),
                                           arcContext, offset));
    }
  }

  modelOp.setStorageBytes(currentByte);
  return success();
}

/// Create a TraceTap attribute for the given `allocOp` if it carries one or
/// more names. Annotates all stores to the allocated state to
/// preserve the association between the write operations and the signal.
void AllocateStatePass::tapNamedState(AllocStateOp allocOp,
                                      IntegerAttr offset) {
  TraceTapAttr tapAttr;
  auto valueType = allocOp.getType().getType();
  auto typeAttr = TypeAttr::get(valueType);
  // Check for "name" or "names" attribute
  if (auto namesAttr = allocOp->getAttrOfType<ArrayAttr>("names")) {
    if (!namesAttr.empty()) {
      tapAttr = TraceTapAttr::get(allocOp.getContext(), typeAttr,
                                  offset.getValue().getZExtValue(), namesAttr);
    }
  } else if (auto nameAttr = allocOp->getAttrOfType<StringAttr>("name")) {
    auto arrayAttr = ArrayAttr::get(nameAttr.getContext(), {nameAttr});
    tapAttr = TraceTapAttr::get(allocOp.getContext(), typeAttr,
                                offset.getValue().getZExtValue(), arrayAttr);
  }
  if (!tapAttr)
    return;
  traceTaps.push_back(tapAttr);
  // Annotate the StateWrite users with the current ModelOp and the newly
  // created tap's index in the array.
  auto indexAttr = IntegerAttr::get(
      IntegerType::get(allocOp.getContext(), 64,
                       IntegerType::SignednessSemantics::Unsigned),
      traceTaps.size() - 1);
  auto modelSymAttr = FlatSymbolRefAttr::get(getOperation().getSymNameAttr());

  for (auto *user : allocOp.getResult().getUsers()) {
    auto writeUser = dyn_cast<RefStoreOp>(user);
    if (writeUser && writeUser.getRef() == allocOp.getResult()) {
      // TODO: Can a store be shared across models?
      assert(!(writeUser.getTraceTapIndex() || writeUser.getTraceTapModel()));
      writeUser.setTraceTapIndexAttr(indexAttr);
      writeUser.setTraceTapModelAttr(modelSymAttr);
    }
  }
}

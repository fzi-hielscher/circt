//===- InsertRefDeallocs.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass inserts an `arc.ref.dealloc` for every buffer allocated by an
// `arc.ref.alloc` at the points where the buffer becomes dead.
//
// The pass operates in two steps:
//
// 1. Merges of buffer references (`local` or `readonly`) through control flow
//    are resolved. Every such block argument of a non-entry block, `scf.if`
//    result, and `scf` loop-carried value gets a dedicated buffer (a "slot"),
//    allocated in the immediate dominator of a merging block or right before
//    a merging `scf` op. The incoming values are copied into the slot, and the
//    slot is forwarded instead. Afterwards, every buffer reaching a use is
//    allocated in a block dominating that use. References of other kinds point
//    into memory not owned by the function, such as the model state, and are
//    left alone.
//
// 2. For every allocation, the set of values that may refer to its buffer is
//    collected, and the points where all of them are dead are determined by a
//    liveness analysis over the region containing the allocation. A
//    deallocation is placed at each of these points.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "arc-insert-ref-deallocs"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_INSERTREFDEALLOCS
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;

/// Check whether `op` produces a reference into the memory referenced by its
/// first operand.
static bool isView(Operation *op) {
  return isa<RefFieldOp, RefArrayElementOp, RefArraySliceOp, RefKindCastOp,
             RefVariantTagOp>(op);
}

/// Return the value that `ref` is a view of, looking through views.
static Value getViewBase(Value ref) {
  while (auto *op = ref.getDefiningOp()) {
    if (!isView(op))
      break;
    ref = op->getOperand(0);
  }
  return ref;
}

/// Check whether `type` is a reference to a buffer owned by the IR: either a
/// `local` reference to a buffer being filled in, or a `readonly` reference to
/// an aggregate value, which borrows a buffer (or a constant).
static bool isBufferRef(Type type) {
  auto refType = dyn_cast<RefType>(type);
  return refType && (refType.getKind() == RefKind::Local ||
                     refType.getKind() == RefKind::Readonly);
}

/// Split the control flow edge from `branch` to its successor `index` by
/// inserting a block that unconditionally branches to the successor. Moves the
/// successor operands to the new branch and returns it.
static cf::BranchOp splitEdge(BranchOpInterface branch, unsigned index) {
  Block *successor = branch->getSuccessor(index);
  auto successorOperands = branch.getSuccessorOperands(index);
  SmallVector<Value> operands(successorOperands.getForwardedOperands());
  auto *edgeBlock = new Block();
  edgeBlock->insertBefore(successor);
  auto builder = OpBuilder::atBlockEnd(edgeBlock);
  auto newBranch =
      cf::BranchOp::create(builder, branch.getLoc(), successor, operands);
  successorOperands.erase(0, successorOperands.size());
  branch->setSuccessor(edgeBlock, index);
  return newBranch;
}

namespace {
/// Inserts deallocations into one function-like operation.
struct DeallocInserter {
  DeallocInserter(Operation *root) : root(root) {}

  LogicalResult run();

private:
  Value createSlot(Type type, Location loc, OpBuilder &builder);
  void copyIntoSlots(OpBuilder &builder, Location loc,
                     MutableArrayRef<OpOperand> operands, ArrayRef<Value> slots,
                     ArrayRef<Value> conflicting);
  LogicalResult resolveBlockArguments(Block *block, Block *slotBlock);
  LogicalResult resolveIf(scf::IfOp op);
  LogicalResult resolveFor(scf::ForOp op);
  LogicalResult resolveWhile(scf::WhileOp op);
  LogicalResult resolveMerges();

  LogicalResult collectAliases(RefAllocOp alloc,
                               SmallSetVector<Value, 8> &aliases);
  LogicalResult insertDeallocs(RefAllocOp alloc);

  /// The function-like operation being processed.
  Operation *root;
};
} // namespace

/// Create a slot buffer at the insertion point of `builder`, which must
/// dominate all edges into the merge and all uses of the merged value. Returns
/// the value to forward in place of a merged reference of type `type`: the
/// buffer itself, or a cast of it to `type`'s kind. The buffer is the slot's
/// owner and the target of the copies.
Value DeallocInserter::createSlot(Type type, Location loc, OpBuilder &builder) {
  auto refType = cast<RefType>(type);
  Value slot =
      RefAllocOp::create(builder, loc, refType.withKind(RefKind::Local));
  if (refType.getKind() != RefKind::Local)
    slot = RefKindCastOp::create(builder, loc, refType, slot);
  return slot;
}

/// Copy the references in `operands` into the corresponding `slots` and
/// replace the operands with the slots. Null slots are skipped. Operands that
/// are views of one of the `conflicting` values are first copied into a
/// temporary buffer, since that value may be one of the slots being written.
void DeallocInserter::copyIntoSlots(OpBuilder &builder, Location loc,
                                    MutableArrayRef<OpOperand> operands,
                                    ArrayRef<Value> slots,
                                    ArrayRef<Value> conflicting) {
  SmallVector<Value> sources;
  for (auto [index, slot] : llvm::enumerate(slots)) {
    Value source = operands[index].get();
    if (slot) {
      Value base = getViewBase(source);
      bool isIdentity = source == conflicting[index];
      if (!isIdentity && llvm::is_contained(conflicting, base)) {
        Value temp = RefAllocOp::create(
            builder, loc,
            cast<RefType>(source.getType()).withKind(RefKind::Local));
        RefCopyOp::create(builder, loc, temp, source);
        source = temp;
      }
      if (isIdentity)
        source = {};
    }
    sources.push_back(source);
  }
  for (auto [index, slot] : llvm::enumerate(slots)) {
    if (!slot)
      continue;
    if (sources[index])
      RefCopyOp::create(builder, loc, getViewBase(slot), sources[index]);
    operands[index].set(slot);
  }
}

/// Give every reference-typed argument of a non-entry block a slot. The slots
/// are created at the beginning of `slotBlock`, which must dominate `block` and
/// all of its predecessors.
LogicalResult DeallocInserter::resolveBlockArguments(Block *block,
                                                     Block *slotBlock) {
  auto slotBuilder = OpBuilder::atBlockBegin(slotBlock);
  SmallVector<Value> slots, args;
  bool anyRefs = false;
  for (auto arg : block->getArguments()) {
    args.push_back(arg);
    if (isBufferRef(arg.getType())) {
      slots.push_back(createSlot(arg.getType(), arg.getLoc(), slotBuilder));
      anyRefs = true;
    } else {
      slots.push_back({});
    }
  }
  if (!anyRefs)
    return success();

  // Copy into the slots on every incoming edge. Edges from terminators with
  // multiple successors are split, such that the copies only execute when the
  // edge is taken.
  SmallVector<std::pair<Operation *, unsigned>> edges;
  for (auto &use : block->getUses())
    edges.push_back({use.getOwner(), use.getOperandNumber()});
  for (auto [term, index] : edges) {
    auto branch = dyn_cast<BranchOpInterface>(term);
    if (!branch)
      return term->emitOpError(
          "cannot forward references to a successor block");
    if (term->getNumSuccessors() > 1) {
      branch = splitEdge(branch, index);
      index = 0;
    }
    auto successorOperands = branch.getSuccessorOperands(index);
    if (successorOperands.getProducedOperandCount() != 0)
      return term->emitOpError(
          "cannot forward references with produced successor operands");
    OpBuilder builder(branch);
    copyIntoSlots(builder, branch.getLoc(),
                  successorOperands.getMutableForwardedOperands(), slots, args);
  }
  return success();
}

/// Give every reference-typed result of an `scf.if` a slot.
LogicalResult DeallocInserter::resolveIf(scf::IfOp op) {
  // The slots are created right before the op, which dominates the merge.
  OpBuilder slotBuilder(op);
  SmallVector<Value> slots;
  for (auto result : op.getResults())
    slots.push_back(isBufferRef(result.getType())
                        ? createSlot(result.getType(), op.getLoc(), slotBuilder)
                        : Value());
  // The values yielded by the branches cannot be views of the slots, since
  // the slots are only accessible through the results of the `scf.if`.
  SmallVector<Value> conflicting(slots.size(), Value());
  for (auto &region : op->getRegions()) {
    if (region.empty())
      continue;
    auto yield = cast<scf::YieldOp>(region.front().getTerminator());
    OpBuilder builder(yield);
    copyIntoSlots(builder, yield.getLoc(), yield.getResultsMutable(), slots,
                  conflicting);
  }
  return success();
}

/// Give every reference-typed iteration argument of an `scf.for` a slot.
LogicalResult DeallocInserter::resolveFor(scf::ForOp op) {
  // The slots are created right before the op, which dominates the merge.
  OpBuilder slotBuilder(op);
  SmallVector<Value> slots;
  for (auto result : op.getResults())
    slots.push_back(isBufferRef(result.getType())
                        ? createSlot(result.getType(), op.getLoc(), slotBuilder)
                        : Value());

  // Copy the initial values into the slots before the loop.
  OpBuilder builder(op);
  SmallVector<Value> noConflicts(slots.size(), Value());
  copyIntoSlots(builder, op.getLoc(), op.getInitArgsMutable(), slots,
                noConflicts);

  // Copy the yielded values into the slots at the end of each iteration. The
  // yielded values may be views of the iteration arguments, which are the
  // slots being written.
  auto yield = cast<scf::YieldOp>(op.getBody()->getTerminator());
  SmallVector<Value> iterArgs(op.getRegionIterArgs());
  builder.setInsertionPoint(yield);
  copyIntoSlots(builder, yield.getLoc(), yield.getResultsMutable(), slots,
                iterArgs);
  return success();
}

/// Give every reference-typed argument of the two regions of an `scf.while` a
/// slot. The arguments of the "before" region are fed by the initial values
/// and the values yielded by the "after" region. The arguments of the "after"
/// region and the results are fed by the `scf.condition`.
LogicalResult DeallocInserter::resolveWhile(scf::WhileOp op) {
  OpBuilder slotBuilder(op);
  auto createSlots = [&](TypeRange types) {
    SmallVector<Value> slots;
    for (auto type : types)
      slots.push_back(isBufferRef(type)
                          ? createSlot(type, op.getLoc(), slotBuilder)
                          : Value());
    return slots;
  };
  auto beforeSlots = createSlots(op.getInits().getTypes());
  auto afterSlots = createSlots(op.getResultTypes());

  // The forwarded values cannot be views of the slots being written, since
  // those are only accessible in the other region or after the loop.
  SmallVector<Value> noBeforeConflicts(beforeSlots.size(), Value());
  SmallVector<Value> noAfterConflicts(afterSlots.size(), Value());
  OpBuilder builder(op);
  copyIntoSlots(builder, op.getLoc(), op.getInitsMutable(), beforeSlots,
                noBeforeConflicts);

  auto condition = op.getConditionOp();
  builder.setInsertionPoint(condition);
  copyIntoSlots(builder, condition.getLoc(), condition.getArgsMutable(),
                afterSlots, noAfterConflicts);

  auto yield = op.getYieldOp();
  builder.setInsertionPoint(yield);
  copyIntoSlots(builder, yield.getLoc(), yield.getResultsMutable(), beforeSlots,
                noBeforeConflicts);
  return success();
}

LogicalResult DeallocInserter::resolveMerges() {
  SmallVector<Block *> blocks;
  SmallVector<Operation *> regionOps;
  auto result = root->walk([&](Operation *op) -> WalkResult {
    // Find block arguments of non-entry blocks.
    for (auto &region : op->getRegions())
      for (auto &block : llvm::drop_begin(region))
        if (llvm::any_of(block.getArgumentTypes(), isBufferRef))
          blocks.push_back(&block);

    // Find region results of local reference type.
    if (op == root || !llvm::any_of(op->getResultTypes(), isBufferRef))
      return WalkResult::advance();
    if (op->getNumRegions() == 0)
      return WalkResult::advance();
    if (!isa<scf::IfOp, scf::ForOp, scf::WhileOp>(op))
      return op->emitOpError("cannot return references from regions");
    regionOps.push_back(op);
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();

  // Place the slots of block arguments in the immediate dominator of the
  // merging block. It dominates all predecessors, since every path to a
  // predecessor continues into the merging block, and lies outside of any loop
  // headed by the merging block. Determine the positions before any edges are
  // split; splitting an edge only adds blocks and preserves the dominance
  // relations among the existing ones.
  DominanceInfo domInfo(root);
  SmallVector<Block *> slotBlocks;
  for (auto *block : blocks) {
    auto *node = domInfo.getNode(block);
    auto *idom = node ? node->getIDom() : nullptr;
    slotBlocks.push_back(idom ? idom->getBlock()
                              : &block->getParent()->front());
  }
  for (auto [block, slotBlock] : llvm::zip(blocks, slotBlocks))
    if (failed(resolveBlockArguments(block, slotBlock)))
      return failure();
  for (auto *op : regionOps) {
    LogicalResult result = success();
    if (auto ifOp = dyn_cast<scf::IfOp>(op))
      result = resolveIf(ifOp);
    else if (auto forOp = dyn_cast<scf::ForOp>(op))
      result = resolveFor(forOp);
    else if (auto whileOp = dyn_cast<scf::WhileOp>(op))
      result = resolveWhile(whileOp);
    if (failed(result))
      return failure();
  }
  return success();
}

/// Collect all values that may refer to the buffer allocated by `alloc`.
LogicalResult
DeallocInserter::collectAliases(RefAllocOp alloc,
                                SmallSetVector<Value, 8> &aliases) {
  SmallVector<Value> worklist;
  auto addAlias = [&](Value value) {
    if (aliases.insert(value))
      worklist.push_back(value);
  };
  addAlias(alloc);

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    for (auto &use : value.getUses()) {
      Operation *user = use.getOwner();
      unsigned operandNumber = use.getOperandNumber();

      // Views and selects produce references into the same buffer.
      if (isView(user)) {
        addAlias(user->getResult(0));
        continue;
      }
      if (auto select = dyn_cast<arith::SelectOp>(user)) {
        if (operandNumber != 0)
          addAlias(select.getResult());
        continue;
      }

      // Calls never return local buffers. Results are written to buffers
      // passed by the caller instead, which remain the only references to
      // them. Other references returned by calls point into memory not owned
      // by the IR.
      if (auto call = dyn_cast<func::CallOp>(user)) {
        if (llvm::any_of(call.getResultTypes(), isBufferRef))
          return call.emitOpError("returns a reference to a buffer");
        continue;
      }

      // `arc.execute` forwards its operands to the body.
      if (auto executeOp = dyn_cast<ExecuteOp>(user)) {
        addAlias(executeOp.getBody().getArgument(operandNumber));
        continue;
      }

      // Branches forward references to their successors.
      if (auto branch = dyn_cast<BranchOpInterface>(user)) {
        if (auto arg = branch.getSuccessorBlockArgument(operandNumber))
          addAlias(*arg);
        continue;
      }

      // Structured control flow forwards references to the region arguments
      // and results.
      if (auto forOp = dyn_cast<scf::ForOp>(user)) {
        if (auto iterArg = forOp.getTiedLoopRegionIterArg(&use)) {
          addAlias(iterArg);
          addAlias(forOp.getTiedLoopResult(&use));
        }
        continue;
      }
      if (auto whileOp = dyn_cast<scf::WhileOp>(user)) {
        addAlias(whileOp.getBeforeArguments()[operandNumber]);
        continue;
      }
      if (auto condition = dyn_cast<scf::ConditionOp>(user)) {
        if (operandNumber == 0)
          continue;
        auto whileOp = cast<scf::WhileOp>(condition->getParentOp());
        addAlias(whileOp.getAfterArguments()[operandNumber - 1]);
        addAlias(whileOp.getResult(operandNumber - 1));
        continue;
      }
      if (auto yield = dyn_cast<scf::YieldOp>(user)) {
        auto *parent = yield->getParentOp();
        if (isa<scf::IfOp>(parent)) {
          addAlias(parent->getResult(operandNumber));
        } else if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
          addAlias(forOp.getRegionIterArgs()[operandNumber]);
          addAlias(forOp.getResult(operandNumber));
        } else if (auto whileOp = dyn_cast<scf::WhileOp>(parent)) {
          addAlias(whileOp.getBeforeArguments()[operandNumber]);
        } else {
          return yield.emitOpError("cannot forward references out of ")
                 << parent->getName();
        }
        continue;
      }

      if (isa<func::ReturnOp>(user))
        return user->emitOpError("returns an allocated buffer");

      // Other operations may only access the buffer, but not produce new
      // references to it.
      if (llvm::any_of(user->getResultTypes(), llvm::IsaPred<RefType>))
        return user->emitOpError(
            "producing references to allocated buffers is not supported");
    }
  }
  return success();
}

/// Insert deallocations for the buffer allocated by `alloc`.
LogicalResult DeallocInserter::insertDeallocs(RefAllocOp alloc) {
  SmallSetVector<Value, 8> aliases;
  if (failed(collectAliases(alloc, aliases)))
    return failure();

  // Determine the last operation using the buffer in each block of the region
  // containing the allocation. Uses in nested regions are attributed to the
  // ancestor operation in that region.
  //
  // The buffer must be dead when the allocation executes. Otherwise a previous
  // instance of the buffer, allocated by an earlier execution of the same
  // operation, would still be live. This is the case if it is used before the
  // allocation in the same block, or live on entry to that block.
  Region *region = alloc->getParentRegion();
  Block *defBlock = alloc->getBlock();
  DenseMap<Block *, Operation *> lastUses;
  for (auto alias : aliases) {
    for (auto *user : alias.getUsers()) {
      auto *op = region->findAncestorOpInRegion(*user);
      assert(op && "aliases should only be used in the allocation's region");
      if (op->getBlock() == defBlock && op->isBeforeInBlock(alloc))
        return alloc.emitOpError(
            "buffer is still live when the allocation executes again");
      auto &lastUse = lastUses[op->getBlock()];
      if (!lastUse || lastUse->isBeforeInBlock(op))
        lastUse = op;
    }
  }

  // Determine the blocks where the buffer is live on entry. Since every use is
  // dominated by the allocation, the backward propagation stops at the
  // definition block.
  DenseSet<Block *> liveIn;
  SmallVector<Block *> worklist;
  for (auto [block, lastUse] : lastUses)
    if (block != defBlock && liveIn.insert(block).second)
      worklist.push_back(block);
  while (!worklist.empty()) {
    Block *block = worklist.pop_back_val();
    for (auto *pred : block->getPredecessors())
      if (pred != defBlock && liveIn.insert(pred).second)
        worklist.push_back(pred);
  }

  auto isLiveOut = [&](Block *block) {
    return llvm::any_of(block->getSuccessors(),
                        [&](Block *succ) { return liveIn.contains(succ); });
  };

  // Place a deallocation where the buffer dies. This is either after the last
  // use in a block where the buffer is not live on exit, or at the beginning
  // of a successor where the buffer is no longer live.
  SmallVector<Block *> liveBlocks;
  for (auto &block : *region)
    if (&block == defBlock || liveIn.contains(&block))
      liveBlocks.push_back(&block);
  for (auto *block : liveBlocks) {
    // If the terminator is the last use, for example by forwarding the buffer
    // to an unused block argument, the buffer dies on the outgoing edges.
    Operation *lastUse = lastUses.lookup(block);
    bool usedByTerminator =
        lastUse && lastUse->hasTrait<OpTrait::IsTerminator>();
    if (!isLiveOut(block) && !usedByTerminator) {
      if (!lastUse)
        lastUse = alloc;
      OpBuilder builder(lastUse->getContext());
      builder.setInsertionPointAfter(lastUse);
      RefDeallocOp::create(builder, alloc.getLoc(), alloc);
      continue;
    }

    auto *term = block->getTerminator();
    if (term->getNumSuccessors() == 0)
      return term->emitOpError("uses an allocated buffer as an operand");
    for (unsigned index = 0; index < term->getNumSuccessors(); ++index) {
      Block *succ = term->getSuccessor(index);
      if (liveIn.contains(succ))
        continue;
      OpBuilder builder(succ->getParent()->getContext());
      if (succ->getSinglePredecessor() == block &&
          llvm::hasSingleElement(succ->getUses())) {
        builder.setInsertionPointToStart(succ);
      } else {
        auto branch = dyn_cast<BranchOpInterface>(term);
        if (!branch)
          return term->emitOpError("cannot split control flow edge");
        builder.setInsertionPoint(splitEdge(branch, index));
      }
      RefDeallocOp::create(builder, alloc.getLoc(), alloc);
    }
  }
  return success();
}

LogicalResult DeallocInserter::run() {
  if (failed(resolveMerges()))
    return failure();
  SmallVector<RefAllocOp> allocs;
  root->walk([&](RefAllocOp op) { allocs.push_back(op); });
  for (auto alloc : allocs)
    if (failed(insertDeallocs(alloc)))
      return failure();
  return success();
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

namespace {
struct InsertRefDeallocsPass
    : public arc::impl::InsertRefDeallocsBase<InsertRefDeallocsPass> {
  void runOnOperation() override;
};
} // namespace

void InsertRefDeallocsPass::runOnOperation() {
  for (auto &op : getOperation().getOps()) {
    if (!isa<func::FuncOp, ModelOp>(op) || op.getRegion(0).empty())
      continue;
    if (failed(DeallocInserter(&op).run()))
      return signalPassFailure();
  }
}

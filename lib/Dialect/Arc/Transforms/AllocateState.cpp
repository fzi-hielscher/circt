//===- AllocateState.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Collect all states allocated in a model into a single state struct. Every
// allocation becomes a field of the struct, and every use of an allocation is
// replaced with a reference to the corresponding field of the model state. The
// pass does not know about the memory layout of the struct. Instead, it
// attaches symbolic metadata about the states to the model, which the layout
// lowering later resolves to concrete offsets.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "circt/Dialect/HW/HWTypes.h"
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
  std::optional<uint64_t> tapNamedState(AllocStateOp allocOp, ArrayAttr names);

  SmallVector<Attribute> traceTaps;
};
} // namespace

/// Return the names under which the state allocated by `op` is visible.
static ArrayAttr getStateNames(Operation *op) {
  SmallVector<Attribute> names;
  if (auto nameAttr = op->getAttrOfType<StringAttr>("name"))
    if (!nameAttr.empty())
      names.push_back(nameAttr);
  if (auto namesAttr = op->getAttrOfType<ArrayAttr>("names"))
    for (auto attr : namesAttr)
      if (auto nameAttr = dyn_cast<StringAttr>(attr))
        if (!nameAttr.empty())
          names.push_back(nameAttr);
  return ArrayAttr::get(op->getContext(), names);
}

/// Return the kind of the state allocated by `op` as reported in the model's
/// metadata.
static StateKind getStateKind(Operation *op) {
  if (isa<RootInputOp>(op))
    return StateKind::Input;
  if (isa<RootOutputOp>(op))
    return StateKind::Output;
  if (op->hasAttr("memory"))
    return StateKind::Memory;
  if (cast<AllocStateOp>(op).getTap())
    return StateKind::Wire;
  return StateKind::Register;
}

void AllocateStatePass::runOnOperation() {
  traceTaps.clear();
  ModelOp modelOp = getOperation();
  auto *context = &getContext();
  LLVM_DEBUG(llvm::dbgs() << "Allocating state in `" << modelOp.getName()
                          << "`\n");

  // All allocations must be located in the model's body block. They are
  // scoped to the model and become fields of the model's state struct.
  Block *block = &modelOp.getBodyBlock();
  Value arcContext = block->getArgument(0);
  SmallVector<Operation *> ops;
  auto result = modelOp.walk([&](Operation *op) {
    if (!isa<AllocStateOp, RootInputOp, RootOutputOp>(op))
      return WalkResult::advance();
    if (op->getBlock() != block) {
      op->emitOpError("must be located in the body of the model");
      return WalkResult::interrupt();
    }
    ops.push_back(op);
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return signalPassFailure();

  // Create one field in the state struct per allocation, and collect the
  // metadata of each state.
  SmallVector<hw::StructType::FieldInfo> fields;
  SmallVector<Attribute> stateInfos;
  for (auto [index, op] : llvm::enumerate(ops)) {
    auto refType = cast<RefType>(op->getResult(0).getType());
    fields.push_back(
        {StringAttr::get(context, "s" + Twine(index)), refType.getType()});

    auto names = getStateNames(op);
    std::optional<uint64_t> tap;
    if (insertTraceTaps)
      if (auto allocStateOp = dyn_cast<AllocStateOp>(op))
        tap = tapNamedState(allocStateOp, names);
    if (names.empty())
      continue;
    stateInfos.push_back(
        StateInfoAttr::get(context, index, getStateKind(op), names, tap,
                           /*offset=*/std::nullopt, /*numBits=*/std::nullopt,
                           /*stride=*/std::nullopt));
  }
  auto structType = hw::StructType::get(context, fields);
  auto stateRefType = RefType::get(structType, RefKind::State);

  // Replace every use of an allocation with a reference to the corresponding
  // field of the model state. Create the accessors right in front of each
  // user, such that clock trees can later be extracted into separate functions
  // without referring to values outside of them.
  for (auto [index, op] : llvm::enumerate(ops)) {
    auto fieldName = fields[index].name;
    for (auto &use : llvm::make_early_inc_range(op->getResult(0).getUses())) {
      ImplicitLocOpBuilder builder(op->getLoc(), use.getOwner());
      auto state = ContextStateOp::create(builder, stateRefType, arcContext);
      use.set(RefFieldOp::create(builder, state, fieldName));
    }
    op->erase();
  }

  modelOp.setStateTypeAttr(TypeAttr::get(structType));
  modelOp.setStateInfoAttr(ArrayAttr::get(context, stateInfos));
  if (!traceTaps.empty())
    modelOp.setTraceTapsAttr(ArrayAttr::get(context, traceTaps));
}

/// Create a TraceTap attribute for the given `allocOp` if it carries one or
/// more names. Annotates all stores to the allocated state to preserve the
/// association between the write operations and the signal. Returns the index
/// of the created trace tap. The tap's offset is resolved by the layout
/// lowering.
std::optional<uint64_t> AllocateStatePass::tapNamedState(AllocStateOp allocOp,
                                                         ArrayAttr names) {
  // Memories are not traced.
  if (allocOp->hasAttr("memory") || names.empty())
    return {};
  auto typeAttr = TypeAttr::get(allocOp.getType().getType());
  traceTaps.push_back(
      TraceTapAttr::get(allocOp.getContext(), typeAttr, 0, names));
  uint64_t tapIndex = traceTaps.size() - 1;

  // Annotate the stores with the current model and the newly created tap's
  // index in the array.
  auto indexAttr = IntegerAttr::get(
      IntegerType::get(allocOp.getContext(), 64,
                       IntegerType::SignednessSemantics::Unsigned),
      tapIndex);
  auto modelSymAttr = FlatSymbolRefAttr::get(getOperation().getSymNameAttr());
  for (auto *user : allocOp.getResult().getUsers()) {
    auto writeUser = dyn_cast<RefStoreOp>(user);
    if (writeUser && writeUser.getRef() == allocOp.getResult()) {
      assert(!(writeUser.getTraceTapIndex() || writeUser.getTraceTapModel()));
      writeUser.setTraceTapIndexAttr(indexAttr);
      writeUser.setTraceTapModelAttr(modelSymAttr);
    }
  }
  return tapIndex;
}

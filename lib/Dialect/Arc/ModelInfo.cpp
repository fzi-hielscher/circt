//===- ModelInfo.cpp - Information about Arc models -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines and computes information about Arc models.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ModelInfo.h"
#include "circt/Dialect/Arc/ArcConstants.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
using namespace circt;
using namespace arc;

LogicalResult circt::arc::collectStates(ModelOp modelOp,
                                        SmallVector<StateInfo> &states,
                                        ArcDataLayout &dataLayout) {
  for (auto &opRef : modelOp.getBodyBlock()) {
    Operation *op = &opRef;
    if (!isa<AllocStateOp, RootInputOp, RootOutputOp>(op))
      continue;

    SmallVector<StringAttr> names;

    auto opName = op->getAttrOfType<StringAttr>("name");
    if (opName && !opName.getValue().empty())
      names.push_back(opName);

    if (auto nameAttrs = op->getAttrOfType<ArrayAttr>("names"))
      for (auto attr : nameAttrs)
        if (auto nameAttr = dyn_cast<StringAttr>(attr))
          if (!nameAttr.empty())
            names.push_back(nameAttr);

    if (names.empty())
      continue;

    auto opOffset = op->getAttrOfType<IntegerAttr>("offset");
    if (!opOffset)
      return op->emitOpError(
          "without allocated offset; run state allocation first");

    StateInfo stateInfo;

    // Memories are allocated as arrays of their words.
    if (op->hasAttr("memory")) {
      auto arrayType = cast<hw::ArrayType>(
          cast<RefType>(op->getResult(0).getType()).getType());
      auto stride = dataLayout.getArrayStride(arrayType);
      if (!stride)
        return op->emitOpError("cannot determine the memory layout of ")
               << arrayType;
      stateInfo.type = StateInfo::Memory;
      stateInfo.offset = opOffset.getValue().getZExtValue();
      stateInfo.numBits =
          cast<IntegerType>(arrayType.getElementType()).getWidth();
      stateInfo.memoryStride = *stride;
      stateInfo.memoryDepth = arrayType.getNumElements();
      for (auto name : names) {
        stateInfo.name = name.getValue();
        states.push_back(stateInfo);
      }
      continue;
    }

    if (isa<AllocStateOp, RootInputOp, RootOutputOp>(op)) {
      auto result = op->getResult(0);
      stateInfo.type = StateInfo::Register;
      if (isa<RootInputOp>(op))
        stateInfo.type = StateInfo::Input;
      else if (isa<RootOutputOp>(op))
        stateInfo.type = StateInfo::Output;
      else if (auto alloc = dyn_cast<AllocStateOp>(op)) {
        if (alloc.getTap())
          stateInfo.type = StateInfo::Wire;
      }
      stateInfo.offset = opOffset.getValue().getZExtValue();
      // Integers report their bit width. Other types report the number of bits
      // they occupy in memory.
      auto valueType = cast<RefType>(result.getType()).getType();
      if (auto intType = dyn_cast<IntegerType>(valueType)) {
        stateInfo.numBits = intType.getWidth();
      } else {
        auto size = dataLayout.getTypeSize(valueType);
        if (!size)
          return op->emitOpError("cannot determine the memory layout of ")
                 << valueType;
        stateInfo.numBits = *size * 8;
      }
      for (auto name : names) {
        stateInfo.name = name.getValue();
        states.push_back(stateInfo);
      }
      continue;
    }
  }

  return success();
}

LogicalResult circt::arc::collectModels(mlir::ModuleOp module,
                                        SmallVector<ModelInfo> &models) {

  for (auto modelOp : module.getOps<ModelOp>()) {
    if (!modelOp.getStorageBytes().has_value())
      return modelOp->emitOpError(
          "missing `storageBytes` attribute; run state allocation first");
    SmallVector<StateInfo> states;
    ArcDataLayout dataLayout(modelOp);
    if (failed(collectStates(modelOp, states, dataLayout)))
      return failure();
    llvm::stable_sort(states,
                      [](auto &a, auto &b) { return a.offset < b.offset; });
    models.emplace_back(std::string(modelOp.getName()),
                        *modelOp.getStorageBytes(), std::move(states),
                        modelOp.getInitialFnAttr(), modelOp.getFinalFnAttr());
  }

  return success();
}

void circt::arc::serializeModelInfoToJson(llvm::raw_ostream &outputStream,
                                          ArrayRef<ModelInfo> models) {
  llvm::json::OStream json(outputStream, 2);

  json.array([&] {
    for (const ModelInfo &model : models) {
      json.object([&] {
        json.attribute("name", model.name);
        json.attribute("numStateBytes", model.numStateBytes);
        json.attribute("stateOffset", kStateOffset);
        json.attribute("initialFnSym", !model.initialFnSym
                                           ? ""
                                           : model.initialFnSym.getValue());
        json.attribute("finalFnSym",
                       !model.finalFnSym ? "" : model.finalFnSym.getValue());
        json.attributeArray("states", [&] {
          for (const auto &state : model.states) {
            json.object([&] {
              json.attribute("name", state.name);
              json.attribute("offset", state.offset);
              json.attribute("numBits", state.numBits);
              auto typeStr = [](StateInfo::Type type) {
                switch (type) {
                case StateInfo::Input:
                  return "input";
                case StateInfo::Output:
                  return "output";
                case StateInfo::Register:
                  return "register";
                case StateInfo::Memory:
                  return "memory";
                case StateInfo::Wire:
                  return "wire";
                }
                return "";
              };
              json.attribute("type", typeStr(state.type));
              if (state.type == StateInfo::Memory) {
                json.attribute("stride", state.memoryStride);
                json.attribute("depth", state.memoryDepth);
              }
            });
          }
        });
      });
    }
  });
}

circt::arc::ModelInfoAnalysis::ModelInfoAnalysis(Operation *container) {
  assert(container->getNumRegions() == 1 && "Expected single region");
  assert(container->getRegion(0).getBlocks().size() == 1 &&
         "Expected single body block");

  for (auto modelOp :
       container->getRegion(0).getBlocks().front().getOps<ModelOp>()) {
    SmallVector<StateInfo> states;
    ArcDataLayout dataLayout(modelOp);
    if (failed(collectStates(modelOp, states, dataLayout))) {
      assert(false && "Failed to collect model states");
      continue;
    }
    llvm::stable_sort(states,
                      [](auto &a, auto &b) { return a.offset < b.offset; });
    assert(modelOp.getStorageBytes().has_value() &&
           "Expected size of storage to be known");
    infoMap.try_emplace(modelOp, std::string(modelOp.getName()),
                        *modelOp.getStorageBytes(), std::move(states),
                        modelOp.getInitialFnAttr(), modelOp.getFinalFnAttr());
  }
}

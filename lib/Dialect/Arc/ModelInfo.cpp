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
                                        bool requireLayout) {
  auto stateInfos = modelOp.getStateInfoAttr();
  auto stateType = modelOp.getStateTypeAttr();
  if (!stateInfos || !stateType) {
    if (!requireLayout)
      return success();
    return modelOp.emitOpError(
        "missing state metadata; run state allocation first");
  }
  auto structType = cast<hw::StructType>(stateType.getValue());

  for (auto attr : stateInfos.getAsRange<StateInfoAttr>()) {
    // Skip states whose layout has not been resolved yet.
    if (!attr.getOffset() || !attr.getNumBits()) {
      if (!requireLayout)
        continue;
      return modelOp.emitOpError(
          "state layout has not been resolved; run the layout lowering first");
    }

    StateInfo stateInfo;
    switch (attr.getKind()) {
    case StateKind::Input:
      stateInfo.type = StateInfo::Input;
      break;
    case StateKind::Output:
      stateInfo.type = StateInfo::Output;
      break;
    case StateKind::Register:
      stateInfo.type = StateInfo::Register;
      break;
    case StateKind::Wire:
      stateInfo.type = StateInfo::Wire;
      break;
    case StateKind::Memory:
      stateInfo.type = StateInfo::Memory;
      break;
    }
    stateInfo.offset = *attr.getOffset();
    stateInfo.numBits = *attr.getNumBits();
    if (auto stride = attr.getStride()) {
      auto arrayType =
          cast<hw::ArrayType>(structType.getElements()[attr.getField()].type);
      stateInfo.stride = *stride;
      stateInfo.depth = arrayType.getNumElements();
    }
    for (auto name : attr.getNames().getAsRange<StringAttr>()) {
      stateInfo.name = name.getValue();
      states.push_back(stateInfo);
    }
  }
  return success();
}

LogicalResult circt::arc::collectModels(mlir::ModuleOp module,
                                        SmallVector<ModelInfo> &models) {

  for (auto modelOp : module.getOps<ModelOp>()) {
    if (!modelOp.getStorageBytes().has_value())
      return modelOp->emitOpError("missing `storageBytes` attribute; run the "
                                  "layout lowering first");
    SmallVector<StateInfo> states;
    if (failed(collectStates(modelOp, states, /*requireLayout=*/true)))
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
              if (state.depth != 0) {
                json.attribute("stride", state.stride);
                json.attribute("depth", state.depth);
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

  // The layout of the model state may not be resolved yet. In that case, only
  // the states with known layout are reported and the number of state bytes is
  // zero.
  for (auto modelOp :
       container->getRegion(0).getBlocks().front().getOps<ModelOp>()) {
    SmallVector<StateInfo> states;
    if (failed(collectStates(modelOp, states, /*requireLayout=*/false))) {
      assert(false && "Failed to collect model states");
      continue;
    }
    llvm::stable_sort(states,
                      [](auto &a, auto &b) { return a.offset < b.offset; });
    infoMap.try_emplace(modelOp, std::string(modelOp.getName()),
                        modelOp.getStorageBytes().value_or(0),
                        std::move(states), modelOp.getInitialFnAttr(),
                        modelOp.getFinalFnAttr());
  }
}

//===- ModelInfo.h - Information about Arc models -------------------------===//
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

#ifndef CIRCT_DIALECT_ARC_MODELINFO_H
#define CIRCT_DIALECT_ARC_MODELINFO_H

#include "circt/Dialect/Arc/ArcOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include <string>

namespace circt {
namespace arc {

/// Gathers information about a given Arc state.
struct StateInfo {
  enum Type { Input, Output, Register, Memory, Wire } type;
  std::string name;
  unsigned offset;
  unsigned numBits;
  /// For arrays of integers, the byte separation between elements and the
  /// number of elements. `numBits` is then the width of one element. Zero for
  /// all other states.
  unsigned stride = 0;
  unsigned depth = 0;
};

/// Gathers information about a given Arc model.
struct ModelInfo {
  std::string name;
  size_t numStateBytes;
  llvm::SmallVector<StateInfo> states;
  mlir::FlatSymbolRefAttr initialFnSym;
  mlir::FlatSymbolRefAttr finalFnSym;

  ModelInfo(std::string name, size_t numStateBytes,
            llvm::SmallVector<StateInfo> states,
            mlir::FlatSymbolRefAttr initialFnSym,
            mlir::FlatSymbolRefAttr finalFnSym)
      : name(std::move(name)), numStateBytes(numStateBytes),
        states(std::move(states)), initialFnSym(initialFnSym),
        finalFnSym(finalFnSym) {}
};

struct ModelInfoAnalysis {
  explicit ModelInfoAnalysis(Operation *container);
  llvm::MapVector<ModelOp, ModelInfo> infoMap;
};

/// Collects information about the states of the provided Arc model and adds it
/// to `states`. If `requireLayout` is set, fails if the layout of the model
/// state has not been resolved yet. Otherwise only states with a resolved
/// layout are reported.
mlir::LogicalResult collectStates(ModelOp modelOp,
                                  llvm::SmallVector<StateInfo> &states,
                                  bool requireLayout);

/// Collects information about all Arc models in the provided `module`,
/// and adds it to `models`.
mlir::LogicalResult collectModels(mlir::ModuleOp module,
                                  llvm::SmallVector<ModelInfo> &models);

/// Serializes `models` to `outputStream` in JSON format.
void serializeModelInfoToJson(llvm::raw_ostream &outputStream,
                              llvm::ArrayRef<ModelInfo> models);

} // namespace arc
} // namespace circt

#endif // CIRCT_DIALECT_ARC_MODELINFO_H

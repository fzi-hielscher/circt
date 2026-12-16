//===- IRInterface.h - ArcRuntime internal API ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declares the runtime functions called from the MLIR model.
//
// This file defines the runtime's internal API. The functions are declared by
// the `arc.runtime_call.*` operations in `ArcRuntimeCalls.td`, from which the
// prototypes, the LLVM declarations, and the lowering are generated.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_RUNTIME_IRINTERFACE_H
#define CIRCT_DIALECT_ARC_RUNTIME_IRINTERFACE_H

// NOLINTBEGIN(readability-identifier-naming)

#ifndef ARC_IR_EXPORT
#ifndef ARC_RUNTIME_JIT_BIND

// Marco definition for the shipped version of the library:
// Symbols have to be visible to allow linking of the precompiled hardware
// model against the static or dynamic runtime library.

#ifdef _WIN32
#define ARC_IR_EXPORT extern "C" __declspec(dllexport)
#else
#define ARC_IR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#else // #ifndef ARC_RUNTIME_JIT_BIND

// Marco definition for the JIT runner version of the library:
// Symbols are deliberately hidden in the executable's symbol table and
// instead explicitly bound at runtime. This avoids issues due to linker GC
// and internalization.

#ifdef _WIN32
#define ARC_IR_EXPORT extern "C"
#else
#define ARC_IR_EXPORT extern "C" __attribute__((visibility("hidden")))
#endif

#endif // #ifndef ARC_RUNTIME_JIT_BIND
#endif // #ifndef ARC_IR_EXPORT

#include "circt/Dialect/Arc/Runtime/Common.h"

#include <stdint.h>

// Forward-declare.
namespace circt {
namespace arc {
namespace runtime {
struct FmtDescriptor;
} // namespace runtime
} // namespace arc
} // namespace circt

// The prototypes are generated from the `arc.runtime_call.*` operations in
// `ArcRuntimeCalls.td`.
#include "circt/Dialect/Arc/ArcRuntimeIRInterface.h.inc"

// NOLINTEND(readability-identifier-naming)
#endif // CIRCT_DIALECT_ARC_RUNTIME_IRINTERFACE_H

//===- ArcConstants.h - Declare Arc dialect constants ------------*- C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_ARCCONSTANTS_H
#define CIRCT_DIALECT_ARC_ARCCONSTANTS_H

namespace circt {
namespace arc {

/// Byte offsets of the fields of a model instance's context, relative to the
/// context pointer. These must match the `ArcState` struct of the runtime.
inline constexpr unsigned kTimeOffset = 32;
inline constexpr unsigned kTerminateFlagOffset = 40;
inline constexpr unsigned kNextWakeupOffset = 48;

/// Byte offset of the model state relative to the context pointer. State
/// offsets assigned by the state allocation are relative to this offset.
inline constexpr unsigned kStateOffset = 64;

} // namespace arc

} // namespace circt

#endif // CIRCT_DIALECT_ARC_ARCCONSTANTS_H

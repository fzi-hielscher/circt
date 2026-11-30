// RUN: circt-opt %s --lower-arc-to-llvm --split-input-file --verify-diagnostics

func.func @AggregateValue(%arg0: i8) -> i8 {
  // expected-error @below {{produces an aggregate value; aggregates must be bufferized before lowering to LLVM}}
  %0 = hw.struct_create (%arg0) : !hw.struct<a: i8>
  %1 = hw.struct_extract %0["a"] : !hw.struct<a: i8>
  return %1 : i8
}

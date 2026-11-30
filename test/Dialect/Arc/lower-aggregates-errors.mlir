// RUN: circt-opt %s --arc-lower-aggregates --split-input-file --verify-diagnostics

// expected-error @below {{uses a union type, which is not supported by Arc}}
func.func @UnionArg(%arg0: !hw.union<a: i8, b: i16>) {
  return
}

// -----

func.func @UnionValue(%arg0: i8) {
  // expected-error @below {{uses a union type, which is not supported by Arc}}
  %0 = hw.union_create "a", %arg0 : !hw.union<a: i8, b: i16>
  return
}

// -----

func.func @NestedUnion(%arg0: !hw.array<2xstruct<u: !hw.union<a: i8>>>) {
// expected-error @-1 {{uses a union type, which is not supported by Arc}}
  return
}

// RUN: circt-opt %s --arc-lower-layout --split-input-file --verify-diagnostics

func.func @LoadAggregate(%arg0: !arc.ref<!hw.struct<a: i8>, local>) -> !hw.struct<a: i8> {
  // expected-error @below {{cannot load a value of type '!hw.struct<a: i8>' as a whole}}
  // expected-error @below {{failed to legalize operation 'arc.ref.load'}}
  %0 = arc.ref.load %arg0 : !arc.ref<!hw.struct<a: i8>, local>
  return %0 : !hw.struct<a: i8>
}

// -----

func.func @StoreAggregate(%arg0: !arc.ref<!hw.array<2xi8>, local>, %arg1: !hw.array<2xi8>) {
  // expected-error @below {{cannot store a value of type '!hw.array<2xi8>' as a whole}}
  // expected-error @below {{failed to legalize operation 'arc.ref.store'}}
  arc.ref.store %arg1, %arg0 : !arc.ref<!hw.array<2xi8>, local>
  return
}

// RUN: circt-opt %s --lower-arc-to-llvm --split-input-file --verify-diagnostics

arc.model @Foo io !hw.modty<> storageBytes 16 {
^bb0(%arg0: !arc.context):
}

func.func @InstantiateWithoutRuntime() -> i64 {
  // expected-error @below {{failed to legalize operation 'arc.sim.instantiate'}}
  %0 = arc.sim.instantiate @Foo as %model {
  }
  return %0 : i64
}

// -----

func.func @InstantiateNonArcModel() -> i64 {
  // expected-error @below {{failed to legalize operation 'arc.sim.instantiate'}}
  %0 = arc.sim.instantiate @Foo as %model {
  }
  return %0 : i64
}

hw.module @Foo() {}

// -----

// expected-error @below {{'llvm.func' op conflicts with the declaration of runtime function 'arcRuntimeIR_eval' of type '!llvm.func<i64 (ptr)>'}}
llvm.func @arcRuntimeIR_eval(!llvm.ptr) -> i32

// -----

// expected-error @below {{'func.func' op conflicts with the declaration of runtime function 'arcRuntimeIR_run' of type '!llvm.func<i64 (ptr)>'}}
func.func private @arcRuntimeIR_run(!llvm.ptr) -> i64

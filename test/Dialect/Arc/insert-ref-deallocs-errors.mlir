// RUN: circt-opt %s --arc-insert-ref-deallocs --split-input-file --verify-diagnostics

func.func @ReturnBuffer() -> !arc.ref<i8, local> {
  %0 = arc.ref.alloc : !arc.ref<i8, local>
  // expected-error @below {{returns an allocated buffer}}
  return %0 : !arc.ref<i8, local>
}

// -----

func.func private @Callee(!arc.ref<i8, local>) -> !arc.ref<i8, local>

func.func @CallReturningLocal() {
  %0 = arc.ref.alloc : !arc.ref<i8, local>
  // expected-error @below {{returns a reference to a buffer}}
  %1 = func.call @Callee(%0) : (!arc.ref<i8, local>) -> !arc.ref<i8, local>
  return
}

// -----

func.func @WhileLoop(%arg0: !arc.ref<i8, local>) {
  // expected-error @below {{cannot return references from regions}}
  %0 = scf.while (%arg1 = %arg0) : (!arc.ref<i8, local>) -> !arc.ref<i8, local> {
    %c = arith.constant true
    scf.condition(%c) %arg1 : !arc.ref<i8, local>
  } do {
  ^bb0(%arg1: !arc.ref<i8, local>):
    scf.yield %arg1 : !arc.ref<i8, local>
  }
  return
}

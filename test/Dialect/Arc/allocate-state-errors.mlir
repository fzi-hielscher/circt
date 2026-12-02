// RUN: circt-opt %s --arc-allocate-state --verify-diagnostics

arc.model @NestedAlloc io !hw.modty<> {
^bb0(%arg0: !arc.storage):
  arc.initial {
    // expected-error @below {{'arc.alloc_state' op must be located in the body of the model}}
    arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  }
}

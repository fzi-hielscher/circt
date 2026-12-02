// RUN: circt-opt %s --arc-extract-initial-and-final-functions --split-input-file --verify-diagnostics

arc.model @NonPureExternalValue io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // expected-note @below {{external value defined here:}}
  %0 = arc.current_time %arg0
  // expected-error @below {{region uses external value}}
  // expected-note @below {{only pure external values can be used}}
  arc.initial {
    %1 = comb.add %0, %0 : i64
  }
}

// -----

func.func private @Victim(!arc.context)

// expected-warning @below {{Existing model initializer 'Victim' will be overridden.}}
// expected-warning @below {{Existing model finalizer 'Victim' will be overridden.}}
arc.model @ExistingInitializerAndFinalizer io !hw.modty<> initializer @Victim finalizer @Victim {
^bb0(%arg0: !arc.context):
  arc.initial {}
  arc.final {}
}

// -----

// expected-error @below {{op containing multiple InitialOps is currently unsupported.}}
// expected-error @below {{op containing multiple FinalOps is currently unsupported.}}
arc.model @MultiInitAndPassThrough io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // expected-note @below {{Conflicting InitialOp:}}
  arc.initial {}
  // expected-note @below {{Conflicting FinalOp:}}
  arc.final {}
  // expected-note @below {{Conflicting InitialOp:}}
  arc.initial {}
  // expected-note @below {{Conflicting FinalOp:}}
  arc.final {}
}

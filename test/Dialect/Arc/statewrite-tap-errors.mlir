// RUN: circt-opt %s --verify-diagnostics --split-input-file

func.func @Foo0(%state: !arc.ref<i8, state>, %val: i8) {
  // expected-error @below {{`@Empty0` does not reference a valid `arc.model`}}
  arc.ref.store %val, %state tap @Empty0[1] : !arc.ref<i8, state>
  return
}

// -----

hw.module @Empty1() {}

func.func @Foo1(%state: !arc.ref<i8, state>, %val: i8) {
  // expected-error @below {{`@Empty1` does not reference a valid `arc.model`}}
  arc.ref.store %val, %state tap @Empty1[1] : !arc.ref<i8, state>
  return
}

// -----

arc.model @Empty2 io !hw.modty<>  {
  ^bb0(%arg0: !arc.context):
}

func.func @Foo2(%state: !arc.ref<i8, state>, %val: i8) {
  // expected-error @below {{referenced model has no trace metadata}}
  arc.ref.store %val, %state tap @Empty2[1] : !arc.ref<i8, state>
  return
}

// -----

arc.model @Empty3 io !hw.modty<>  traceTaps [#arc.trace_tap<i8, 0, ["foo"]>] {
  ^bb0(%arg0: !arc.context):
}

func.func @Foo3(%state: !arc.ref<i8, state>, %val: i8) {
  // expected-error @below {{tap index exceeds model's tap array}}
  arc.ref.store %val, %state tap @Empty3[1] : !arc.ref<i8, state>
  return
}

// -----

arc.model @Empty4 io !hw.modty<> traceTaps [#arc.trace_tap<i8, 0, ["foo"]>, #arc.trace_tap<i1, 1, ["bar"]>] {
  ^bb0(%arg0: !arc.context):
}

func.func @Foo4(%state: !arc.ref<i8, state>, %val: i8) {
  // expected-error @below {{incorrect signal type in referenced tap attribute}}
  arc.ref.store %val, %state tap @Empty4[1] : !arc.ref<i8, state>
  return
}

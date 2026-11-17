// RUN: circt-translate %s --export-arc-model-info --split-input-file --verify-diagnostics

arc.model @Foo io !hw.modty<> storageBytes 42 {
^bb0(%arg0: !arc.context):
  // ignore unnamed
  arc.alloc_state : !arc.ref<i1, state>
  // expected-error @below {{'arc.alloc_state' op without allocated offset}}
  arc.alloc_state {name = "foo"} : !arc.ref<i1, state>
}

// -----
arc.model @Foo io !hw.modty<input foo : i1> storageBytes 42 {
^bb0(%arg0: !arc.context):
  // ignore unnamed
  arc.root_input "" : !arc.ref<i1, state>
  // expected-error @below {{'arc.root_input' op without allocated offset}}
  arc.root_input "foo" : !arc.ref<i1, state>
}

// -----
arc.model @Foo io !hw.modty<output foo : i1> storageBytes 42 {
^bb0(%arg0: !arc.context):
  // ignore unnamed
  arc.root_output "" : !arc.ref<i1, state>
  // expected-error @below {{'arc.root_output' op without allocated offset}}
  arc.root_output "foo" : !arc.ref<i1, state>
}

// -----
arc.model @Foo io !hw.modty<> storageBytes 42 {
^bb0(%arg0: !arc.context):
  // ignore unnamed
  arc.alloc_state {memory} : !arc.ref<!hw.array<4xi1>, state>
  // expected-error @below {{'arc.alloc_state' op without allocated offset}}
  arc.alloc_state {memory, name = "foo"} : !arc.ref<!hw.array<4xi1>, state>
}

// -----
// expected-error @below {{'arc.model' op missing `storageBytes` attribute}}
arc.model @Foo io !hw.modty<> {
^bb0(%arg0: !arc.context):
}

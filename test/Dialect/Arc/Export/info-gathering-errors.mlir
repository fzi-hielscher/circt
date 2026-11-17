// RUN: circt-translate %s --export-arc-model-info --split-input-file --verify-diagnostics

// expected-error @below {{'arc.model' op missing state metadata; run state allocation first}}
arc.model @Foo io !hw.modty<> storageBytes 42 {
^bb0(%arg0: !arc.context):
}

// -----
// expected-error @below {{'arc.model' op state layout has not been resolved; run the layout lowering first}}
arc.model @Foo io !hw.modty<> storageBytes 42 attributes {
  stateType = !hw.struct<s0: i1>,
  stateInfo = [#arc.state_info<field = 0, kind = register, names = ["foo"]>]
} {
^bb0(%arg0: !arc.context):
}

// -----
// expected-error @below {{'arc.model' op missing `storageBytes` attribute}}
arc.model @Foo io !hw.modty<> {
^bb0(%arg0: !arc.context):
}

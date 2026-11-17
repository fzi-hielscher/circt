// RUN: circt-translate %s --export-arc-model-info | FileCheck %s

// CHECK-LABEL: "name": "Foo"
// CHECK-DAG: "numStateBytes": 5724
// CHECK-DAG: "stateOffset": 64
arc.model @Foo io !hw.modty<input a : i19, output b : i42> storageBytes 5724 {
^bb0(%arg0: !arc.context):
  // CHECK:      "name": "a"
  // CHECK-NEXT: "offset": 0
  // CHECK-NEXT: "numBits": 19
  // CHECK-NEXT: "type": "input"
  arc.root_input "a" {offset = 0} : !arc.ref<i19, state>

  // CHECK:      "name": "b"
  // CHECK-NEXT: "offset": 16
  // CHECK-NEXT: "numBits": 42
  // CHECK-NEXT: "type": "output"
  arc.root_output "b" {offset = 16} : !arc.ref<i42, state>
}

// CHECK-LABEL: "name": "Bar"
// CHECK-DAG: "numStateBytes": 9001
arc.model @Bar io !hw.modty<> storageBytes 9001  {
^bb0(%arg0: !arc.context):
  // CHECK-NOT: "offset": "420"
  arc.alloc_state {offset = 420} : !arc.ref<i11, state>

  // CHECK:      "name": "x"
  // CHECK-NEXT: "offset": 24
  // CHECK-NEXT: "numBits": 63
  // CHECK-NEXT: "type": "register"
  arc.alloc_state {name = "x", offset = 24} : !arc.ref<i63, state>

  // CHECK:      "name": "y"
  // CHECK-NEXT: "offset": 48
  // CHECK-NEXT: "numBits": 17
  // CHECK-NEXT: "type": "memory"
  // CHECK-NEXT: "stride": 4
  // CHECK-NEXT: "depth": 5
  arc.alloc_state {memory, name = "y", offset = 48} : !arc.ref<!hw.array<5xi17>, state>

  // CHECK:      "name": "z"
  // CHECK-NEXT: "offset": 92
  // CHECK-NEXT: "numBits": 1337
  // CHECK-NEXT: "type": "wire"
  arc.alloc_state tap {name = "z", offset = 92} : !arc.ref<i1337, state>
}

// CHECK-LABEL: "name": "Alpha"
// CHECK: "initialFnSym": "AlphaInitialize"
// CHECK: "finalFnSym": "AlphaFinalize"
arc.model @Alpha io !hw.modty<> storageBytes 4 initializer @AlphaInitialize finalizer @AlphaFinalize {
^bb0(%arg0: !arc.context):
}

func.func private @AlphaInitialize(!arc.context)
func.func private @AlphaFinalize(!arc.context)

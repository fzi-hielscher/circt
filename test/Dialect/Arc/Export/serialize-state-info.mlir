// RUN: circt-translate %s --export-arc-model-info | FileCheck %s

// CHECK-LABEL: "name": "Foo"
// CHECK-DAG: "numStateBytes": 5724
// CHECK-DAG: "stateOffset": 64
// CHECK:      "name": "a"
// CHECK-NEXT: "offset": 0
// CHECK-NEXT: "numBits": 19
// CHECK-NEXT: "type": "input"
// CHECK:      "name": "b"
// CHECK-NEXT: "offset": 16
// CHECK-NEXT: "numBits": 42
// CHECK-NEXT: "type": "output"
arc.model @Foo io !hw.modty<input a : i19, output b : i42> storageBytes 5724 attributes {
  stateType = !hw.struct<s0: i19, s1: i42>,
  stateInfo = [
    #arc.state_info<field = 0, kind = input, names = ["a"], offset = 0, numBits = 19>,
    #arc.state_info<field = 1, kind = output, names = ["b"], offset = 16, numBits = 42>
  ]
} {
^bb0(%arg0: !arc.context):
}

// States without names are not reported.
// CHECK-LABEL: "name": "Bar"
// CHECK-DAG: "numStateBytes": 9001
// CHECK:      "name": "x"
// CHECK-NEXT: "offset": 24
// CHECK-NEXT: "numBits": 63
// CHECK-NEXT: "type": "register"
// CHECK:      "name": "y"
// CHECK-NEXT: "offset": 48
// CHECK-NEXT: "numBits": 17
// CHECK-NEXT: "type": "memory"
// CHECK-NEXT: "stride": 4
// CHECK-NEXT: "depth": 5
// CHECK:      "name": "z"
// CHECK-NEXT: "offset": 92
// CHECK-NEXT: "numBits": 1337
// CHECK-NEXT: "type": "wire"
// CHECK:      "name": "w"
// CHECK-NEXT: "offset": 264
// CHECK-NEXT: "numBits": 8
// CHECK-NEXT: "type": "register"
// CHECK-NEXT: "stride": 1
// CHECK-NEXT: "depth": 3
arc.model @Bar io !hw.modty<> storageBytes 9001 attributes {
  stateType = !hw.struct<s0: i11, s1: i63, s2: !hw.array<5xi17>, s3: i1337, s4: !hw.array<3xi8>>,
  stateInfo = [
    #arc.state_info<field = 1, kind = register, names = ["x"], offset = 24, numBits = 63>,
    #arc.state_info<field = 2, kind = memory, names = ["y"], offset = 48, numBits = 17, stride = 4>,
    #arc.state_info<field = 3, kind = wire, names = ["z"], offset = 92, numBits = 1337>,
    #arc.state_info<field = 4, kind = register, names = ["w"], offset = 264, numBits = 8, stride = 1>
  ]
} {
^bb0(%arg0: !arc.context):
}

// CHECK-LABEL: "name": "Alpha"
// CHECK: "initialFnSym": "AlphaInitialize"
// CHECK: "finalFnSym": "AlphaFinalize"
arc.model @Alpha io !hw.modty<> storageBytes 4 initializer @AlphaInitialize finalizer @AlphaFinalize attributes {
  stateType = !hw.struct<>,
  stateInfo = []
} {
^bb0(%arg0: !arc.context):
}

func.func private @AlphaInitialize(!arc.context)
func.func private @AlphaFinalize(!arc.context)

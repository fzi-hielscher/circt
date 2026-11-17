// RUN: circt-opt %s --arc-allocate-state=trace-taps=false | FileCheck %s --check-prefixes=CHECK,NOTAPS
// RUN: circt-opt %s --arc-allocate-state=trace-taps=true  | FileCheck %s --check-prefixes=CHECK,TAPS

// CHECK: !arc_state = !arc.ref<!hw.struct<s0: i1, s1: i1, s2: i1, s3: i16, s4: i8, s5: !hw.array<4xi32>>, state>

// Every allocation becomes a field of the model's state struct. The pass only
// records symbolic metadata about the states; offsets are resolved later by the
// layout lowering.
// CHECK-LABEL: arc.model @test
// CHECK-NOT:   storageBytes
// NOTAPS-NOT:  traceTaps
// TAPS-SAME:   traceTaps [#arc.trace_tap<i16, 0, ["foo", "bar"]>, #arc.trace_tap<i8, 0, ["baz"]>]
// CHECK-SAME:  stateInfo = [
// CHECK-SAME:    #arc.state_info<field = 1, kind = input, names = ["x"]>
// CHECK-SAME:    #arc.state_info<field = 2, kind = output, names = ["y"]>
// NOTAPS-SAME:   #arc.state_info<field = 3, kind = register, names = ["foo", "bar"]>
// TAPS-SAME:     #arc.state_info<field = 3, kind = register, names = ["foo", "bar"], tap = 0>
// NOTAPS-SAME:   #arc.state_info<field = 4, kind = wire, names = ["baz"]>
// TAPS-SAME:     #arc.state_info<field = 4, kind = wire, names = ["baz"], tap = 1>
// CHECK-SAME:    #arc.state_info<field = 5, kind = memory, names = ["mem"]>
// CHECK-SAME:  ]
// CHECK-SAME:  stateType = !hw.struct<s0: i1, s1: i1, s2: i1, s3: i16, s4: i8, s5: !hw.array<4xi32>>
arc.model @test io !hw.modty<input x : i1, output y : i1> {
^bb0(%arg0: !arc.context):
  // CHECK-NEXT: ^bb0([[CTX:%.+]]: !arc.context):
  // CHECK-NEXT: [[STATE:%.+]] = arc.context.state [[CTX]] : !arc_state
  // CHECK-NEXT: [[S0:%.+]] = arc.ref.field [[STATE]]["s0"] : !arc_state
  // CHECK-NEXT: arc.ref.field [[STATE]]["s1"] : !arc_state
  // CHECK-NEXT: arc.ref.field [[STATE]]["s2"] : !arc_state
  // CHECK-NEXT: [[S3:%.+]] = arc.ref.field [[STATE]]["s3"] : !arc_state
  // CHECK-NEXT: arc.ref.field [[STATE]]["s4"] : !arc_state
  // CHECK-NEXT: arc.ref.field [[STATE]]["s5"] : !arc_state
  %0 = arc.alloc_state : !arc.ref<i1, state>
  %in_x = arc.root_input "x" : !arc.ref<i1, state>
  %out_y = arc.root_output "y" : !arc.ref<i1, state>
  %1 = arc.alloc_state {names = ["foo", "bar"]} : !arc.ref<i16, state>
  %2 = arc.alloc_state tap {name = "baz"} : !arc.ref<i8, state>
  %3 = arc.alloc_state {memory, name = "mem"} : !arc.ref<!hw.array<4xi32>, state>

  // All uses of a state share a single accessor.
  // CHECK-NEXT: arc.initial {
  arc.initial {
    %c = hw.constant 1 : i16
    // CHECK: hw.constant
    // TAPS-NEXT: arc.ref.store {{%.+}}, [[S3]] tap @test[0] : !arc.ref<i16, state>
    // NOTAPS-NEXT: arc.ref.store {{%.+}}, [[S3]] : !arc.ref<i16, state>
    arc.ref.store %c, %1 : !arc.ref<i16, state>
    // CHECK-NEXT: scf.execute_region {
    scf.execute_region {
      // CHECK-NEXT: arc.ref.load [[S0]] : !arc.ref<i1, state>
      %v = arc.ref.load %0 : !arc.ref<i1, state>
      scf.yield
    }
  }
}

// A model without states has an empty state struct.
// CHECK-LABEL: arc.model @Empty
// CHECK-SAME:  stateInfo = []
// CHECK-SAME:  stateType = !hw.struct<>
arc.model @Empty io !hw.modty<> {
^bb0(%arg0: !arc.context):
}

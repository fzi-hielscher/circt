// RUN: circt-opt %s --arc-lower-layout | FileCheck %s

// The layout pass lowers all layout-dependent operations to byte pointer
// arithmetic and leaves layout-independent operations untouched.

// CHECK-LABEL: func.func @Element
// CHECK-SAME:    %arg0: !arc.ref<!hw.array<3xstruct<a: i8, b: i32>>, local> {llvm.dereferenceable = 24 : i64}
func.func @Element(%arg0: !arc.ref<!hw.array<3x!hw.struct<a: i8, b: i32>>, local>, %arg1: index) -> i32 {
  // CHECK-NOT: arc.ref.
  // CHECK: [[STRIDE:%.+]] = llvm.mlir.constant(8 : i64)
  // CHECK: [[OFFSET:%.+]] = llvm.mul {{%.+}}, [[STRIDE]]
  // CHECK: [[ELEM:%.+]] = llvm.getelementptr {{%.+}}[[[OFFSET]]]
  // CHECK: [[FIELD:%.+]] = llvm.getelementptr [[ELEM]][4]
  // CHECK: [[RESULT:%.+]] = llvm.load [[FIELD]] <alignment = 4> : !llvm.ptr -> i32
  // CHECK: return [[RESULT]]
  %0 = arc.ref.array_element %arg0[%arg1] : !arc.ref<!hw.array<3x!hw.struct<a: i8, b: i32>>, local>
  %1 = arc.ref.field %0["b"] : !arc.ref<!hw.struct<a: i8, b: i32>, local>
  %2 = arc.ref.load %1 : !arc.ref<i32, local>
  return %2 : i32
}

// Aggregates are only accessed through references to their leaves.
// CHECK-LABEL: func.func @CopyAggregate
// CHECK: "llvm.intr.memmove"
func.func @CopyAggregate(%arg0: !arc.ref<!hw.struct<a: i8, b: i32>, local>, %arg1: !arc.ref<!hw.struct<a: i8, b: i32>, state>) {
  arc.ref.copy %arg1, %arg0 : !arc.ref<!hw.struct<a: i8, b: i32>, state>, !arc.ref<!hw.struct<a: i8, b: i32>, local>
  return
}

// Layout-independent operations remain for the Arc to LLVM lowering.
// CHECK-LABEL: func.func @StateRead
func.func @StateRead(%arg0: !arc.context) -> i32 {
  // CHECK-NEXT: [[STATE:%.+]] = arc.context.state %arg0
  // CHECK-NEXT: [[PTR:%.+]] = builtin.unrealized_conversion_cast [[STATE]]
  // CHECK-NEXT: [[FIELD:%.+]] = llvm.getelementptr [[PTR]][4]
  // CHECK-NEXT: llvm.load [[FIELD]] <alignment = 4> : !llvm.ptr -> i32
  %state0 = arc.context.state %arg0 : !arc.ref<!hw.struct<a: i8, s: i32>, state>
  %0 = arc.ref.field %state0["s"] : !arc.ref<!hw.struct<a: i8, s: i32>, state>
  %1 = arc.ref.load %0 : !arc.ref<i32, state>
  return %1 : i32
}

// The layout of a model's state struct is resolved, including the offsets of
// its states and trace taps. Arrays of integers report the element width and
// stride regardless of their kind; other aggregates report their size.
// CHECK-LABEL: arc.model @Model
// CHECK-SAME: storageBytes 28
// CHECK-SAME: traceTaps [#arc.trace_tap<i16, 2, ["b"]>]
// CHECK-SAME: stateInfo = [
// CHECK-SAME:   #arc.state_info<field = 0, kind = input, names = ["a"], offset = 0, numBits = 1>
// CHECK-SAME:   #arc.state_info<field = 1, kind = register, names = ["b"], tap = 0, offset = 2, numBits = 16>
// CHECK-SAME:   #arc.state_info<field = 2, kind = memory, names = ["c"], offset = 4, numBits = 19, stride = 4>
// CHECK-SAME:   #arc.state_info<field = 3, kind = register, names = ["d"], offset = 20, numBits = 32>
// CHECK-SAME:   #arc.state_info<field = 4, kind = register, names = ["e"], offset = 24, numBits = 8, stride = 1>
// CHECK-SAME:   #arc.state_info<field = 5, kind = register, names = ["f"], offset = 26, numBits = 16>
arc.model @Model io !hw.modty<> traceTaps [#arc.trace_tap<i16, 0, ["b"]>] attributes {
  stateType = !hw.struct<s0: i1, s1: i16, s2: !hw.array<4xi19>, s3: !hw.struct<x: i8, y: i16>, s4: !hw.array<2xi8>, s5: !hw.array<2x!hw.struct<x: i8>>>,
  stateInfo = [
    #arc.state_info<field = 0, kind = input, names = ["a"]>,
    #arc.state_info<field = 1, kind = register, names = ["b"], tap = 0>,
    #arc.state_info<field = 2, kind = memory, names = ["c"]>,
    #arc.state_info<field = 3, kind = register, names = ["d"]>,
    #arc.state_info<field = 4, kind = register, names = ["e"]>,
    #arc.state_info<field = 5, kind = register, names = ["f"]>
  ]
} {
^bb0(%arg0: !arc.context):
}

// CHECK-LABEL: arc.runtime.model @arcRuntimeModel_Model "Model" numStateBytes 28
// CHECK-SAME: traceTaps [#arc.trace_tap<i16, 2, ["b"]>]
arc.runtime.model @arcRuntimeModel_Model "Model" numStateBytes 0 traceTaps [#arc.trace_tap<i16, 0, ["b"]>]

// RUN: circt-opt %s --arc-lower-layout | FileCheck %s

// The layout pass lowers all layout-dependent operations to byte pointer
// arithmetic and leaves layout-independent operations untouched.

// CHECK-LABEL: func.func @Element
// CHECK-SAME:    %arg0: !arc.ref<!hw.array<3xstruct<a: i8, b: i32>>, local> {llvm.dereferenceable = 24 : i64}
func.func @Element(%arg0: !arc.ref<!hw.array<3x!hw.struct<a: i8, b: i32>>, local>, %arg1: index) -> !hw.struct<a: i8, b: i32> {
  // CHECK-NOT: arc.ref.
  // CHECK: [[STRIDE:%.+]] = llvm.mlir.constant(8 : i64)
  // CHECK: [[OFFSET:%.+]] = llvm.mul {{%.+}}, [[STRIDE]]
  // CHECK: [[ELEM:%.+]] = llvm.getelementptr {{%.+}}[[[OFFSET]]]
  // CHECK: [[FIELD:%.+]] = llvm.getelementptr [[ELEM]][0]
  // CHECK: llvm.load [[FIELD]] <alignment = 1> : !llvm.ptr -> i8
  // CHECK: [[FIELD:%.+]] = llvm.getelementptr [[ELEM]][4]
  // CHECK: llvm.load [[FIELD]] <alignment = 4> : !llvm.ptr -> i32
  // CHECK: [[RESULT:%.+]] = builtin.unrealized_conversion_cast {{%.+}} : !llvm.struct<(i32, i8)> to !hw.struct<a: i8, b: i32>
  // CHECK: return [[RESULT]]
  %0 = arc.ref.array_element %arg0[%arg1] : !arc.ref<!hw.array<3x!hw.struct<a: i8, b: i32>>, local>
  %1 = arc.ref.load %0 : !arc.ref<!hw.struct<a: i8, b: i32>, local>
  return %1 : !hw.struct<a: i8, b: i32>
}

// Layout-independent operations remain for the Arc to LLVM lowering.
// CHECK-LABEL: func.func @StateRead
func.func @StateRead(%arg0: !arc.context) -> i32 {
  // CHECK-NEXT: [[STATE:%.+]] = arc.context.state_offset %arg0[4]
  // CHECK-NEXT: [[PTR:%.+]] = builtin.unrealized_conversion_cast [[STATE]]
  // CHECK-NEXT: llvm.load [[PTR]] <alignment = 4> : !llvm.ptr -> i32
  %0 = arc.context.state_offset %arg0[4] : !arc.ref<i32, state>
  %1 = arc.ref.load %0 : !arc.ref<i32, state>
  return %1 : i32
}

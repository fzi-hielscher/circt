// RUN: circt-opt %s | circt-opt | FileCheck %s

// CHECK: arc.ref.global @Const : !hw.array<2xi32> = [123 : i32, 456 : i32]
arc.ref.global @Const : !hw.array<2xi32> = [123 : i32, 456 : i32]
// CHECK: arc.ref.global "private" @StructConst : !hw.struct<a: i1, b: !hw.array<2xi8>> = [true, [1 : i8, 2 : i8]]
arc.ref.global "private" @StructConst : !hw.struct<a: i1, b: !hw.array<2xi8>> = [true, [1 : i8, 2 : i8]]
// CHECK: arc.ref.global @IntConst : i42 = 9001 : i42
arc.ref.global @IntConst : i42 = 9001 : i42

// CHECK-LABEL: func.func @Variants
func.func @Variants(%arg0: !arc.ref<!sim.variant<a: i8, b: !hw.struct<x: i16>>, local>) {
  // CHECK: [[T:%.+]] = arc.ref.variant_tag %arg0 : !arc.ref<!sim.variant<a: i8, b: !hw.struct<x: i16>>, local>
  %0 = arc.ref.variant_tag %arg0 : !arc.ref<!sim.variant<a: i8, b: !hw.struct<x: i16>>, local>
  // CHECK: arc.ref.load [[T]] : !arc.ref<i8, local>
  %1 = arc.ref.load %0 : !arc.ref<i8, local>
  // CHECK: [[B:%.+]] = arc.ref.field %arg0["b"] : !arc.ref<!sim.variant<a: i8, b: !hw.struct<x: i16>>, local>
  %2 = arc.ref.field %arg0["b"] : !arc.ref<!sim.variant<a: i8, b: !hw.struct<x: i16>>, local>
  // CHECK: arc.ref.field [[B]]["x"] : !arc.ref<!hw.struct<x: i16>, local>
  %3 = arc.ref.field %2["x"] : !arc.ref<!hw.struct<x: i16>, local>
  return
}

// CHECK-LABEL: func.func @Refs
func.func @Refs(%arg0: !arc.ref<!hw.array<4xi32>, state>, %arg1: index, %arg2: i32) {
  // CHECK: [[A:%.+]] = arc.ref.alloc : !arc.ref<!hw.array<4xi32>, local>
  %0 = arc.ref.alloc : !arc.ref<!hw.array<4xi32>, local>
  // CHECK: arc.ref.copy [[A]], %arg0 : !arc.ref<!hw.array<4xi32>, local>, !arc.ref<!hw.array<4xi32>, state>
  arc.ref.copy %0, %arg0 : !arc.ref<!hw.array<4xi32>, local>, !arc.ref<!hw.array<4xi32>, state>
  // CHECK: arc.ref.zero [[A]] : !arc.ref<!hw.array<4xi32>, local>
  arc.ref.zero %0 : !arc.ref<!hw.array<4xi32>, local>
  // CHECK: [[D:%.+]] = arc.ref.alloc : !arc.ref<i32, local>
  %d = arc.ref.alloc : !arc.ref<i32, local>
  // CHECK: arc.ref.dealloc [[D]] : !arc.ref<i32, local>
  arc.ref.dealloc %d : !arc.ref<i32, local>
  // CHECK: [[E:%.+]] = arc.ref.array_element [[A]][%arg1] : !arc.ref<!hw.array<4xi32>, local>
  %2 = arc.ref.array_element %0[%arg1] : !arc.ref<!hw.array<4xi32>, local>
  // CHECK: arc.ref.store %arg2, [[E]] : !arc.ref<i32, local>
  arc.ref.store %arg2, %2 : !arc.ref<i32, local>
  // CHECK: arc.ref.load [[E]] : !arc.ref<i32, local>
  %3 = arc.ref.load %2 : !arc.ref<i32, local>
  // CHECK: arc.ref.array_slice [[A]][%arg1] : !arc.ref<!hw.array<4xi32>, local> -> !arc.ref<!hw.array<2xi32>, local>
  %4 = arc.ref.array_slice %0[%arg1] : !arc.ref<!hw.array<4xi32>, local> -> !arc.ref<!hw.array<2xi32>, local>
  // CHECK: [[G:%.+]] = arc.ref.get_global @Const : !arc.ref<!hw.array<2xi32>, readonly>
  %5 = arc.ref.get_global @Const : !arc.ref<!hw.array<2xi32>, readonly>
  // CHECK: arc.ref.load [[G]] : !arc.ref<!hw.array<2xi32>, readonly>
  %6 = arc.ref.load %5 : !arc.ref<!hw.array<2xi32>, readonly>
  // CHECK: [[R:%.+]] = arc.ref.kind_cast [[A]] : !arc.ref<!hw.array<4xi32>, local> to !arc.ref<!hw.array<4xi32>, readonly>
  %7 = arc.ref.kind_cast %0 : !arc.ref<!hw.array<4xi32>, local> to !arc.ref<!hw.array<4xi32>, readonly>
  // CHECK: arc.ref.load [[R]] : !arc.ref<!hw.array<4xi32>, readonly>
  %8 = arc.ref.load %7 : !arc.ref<!hw.array<4xi32>, readonly>
  return
}

// CHECK-LABEL: func.func @Fields
func.func @Fields(%arg0: !arc.ref<!hw.struct<a: i8, b: !hw.array<2xi4>>, traced_state>) -> i4 {
  // CHECK: [[B:%.+]] = arc.ref.field %arg0["b"] : !arc.ref<!hw.struct<a: i8, b: !hw.array<2xi4>>, traced_state>
  %0 = arc.ref.field %arg0["b"] : !arc.ref<!hw.struct<a: i8, b: !hw.array<2xi4>>, traced_state>
  // CHECK: [[S:%.+]] = arc.ref.kind_cast [[B]] : !arc.ref<!hw.array<2xi4>, traced_state> to !arc.ref<!hw.array<2xi4>, state>
  %1 = arc.ref.kind_cast %0 : !arc.ref<!hw.array<2xi4>, traced_state> to !arc.ref<!hw.array<2xi4>, state>
  %c0 = arith.constant 0 : index
  // CHECK: arc.ref.array_element [[S]][{{%.+}}] : !arc.ref<!hw.array<2xi4>, state>
  %2 = arc.ref.array_element %1[%c0] : !arc.ref<!hw.array<2xi4>, state>
  %3 = arc.ref.load %2 : !arc.ref<i4, state>
  return %3 : i4
}

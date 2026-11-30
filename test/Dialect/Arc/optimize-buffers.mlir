// RUN: circt-opt %s --arc-optimize-buffers | FileCheck %s

// A buffer that is only copied into the sret buffer before returning is
// replaced by the sret buffer.
// CHECK-LABEL: func.func @ReturnOfAlloc
// CHECK-SAME: (%[[SRET:.+]]: !arc.ref<!hw.array<2xi32>, local>, %[[X:.+]]: i32)
// CHECK-NEXT: %[[C0:.+]] = arith.constant 0 : index
// CHECK-NEXT: %[[E:.+]] = arc.ref.array_element %[[SRET]][%[[C0]]]
// CHECK-NEXT: arc.ref.store %[[X]], %[[E]]
// CHECK-NEXT: return %[[SRET]]
func.func @ReturnOfAlloc(%arg0: !arc.ref<!hw.array<2xi32>, local>, %x: i32) -> !arc.ref<!hw.array<2xi32>, local> {
  %0 = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
  %c0 = arith.constant 0 : index
  %1 = arc.ref.array_element %0[%c0] : !arc.ref<!hw.array<2xi32>, local>
  arc.ref.store %x, %1 : !arc.ref<i32, local>
  arc.ref.copy %arg0, %0 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return %arg0 : !arc.ref<!hw.array<2xi32>, local>
}

func.func private @Callee(!arc.ref<!hw.array<2xi32>, local>, i32) -> (i32, !arc.ref<!hw.array<2xi32>, local>)

// The buffer returned by a call is found through the sret operand of the call,
// which follows the call's non-reference results.
// CHECK-LABEL: func.func @ReturnOfCall
// CHECK-SAME: (%[[SRET:.+]]: !arc.ref<!hw.array<2xi32>, local>, %[[X:.+]]: i32)
// CHECK-NEXT: %[[CALL:.+]]:2 = call @Callee(%[[SRET]], %[[X]])
// CHECK-NEXT: return %[[SRET]]
func.func @ReturnOfCall(%arg0: !arc.ref<!hw.array<2xi32>, local>, %x: i32) -> !arc.ref<!hw.array<2xi32>, local> {
  %0 = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
  %1:2 = func.call @Callee(%0, %x) : (!arc.ref<!hw.array<2xi32>, local>, i32) -> (i32, !arc.ref<!hw.array<2xi32>, local>)
  arc.ref.copy %arg0, %1#1 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return %arg0 : !arc.ref<!hw.array<2xi32>, local>
}

// Buffers that are not freshly allocated are not replaced.
// CHECK-LABEL: func.func @ReturnOfArg
// CHECK-NEXT: arc.ref.copy %arg0, %arg1
// CHECK-NEXT: return %arg0
func.func @ReturnOfArg(%arg0: !arc.ref<!hw.array<2xi32>, local>, %arg1: !arc.ref<!hw.array<2xi32>, local>) -> !arc.ref<!hw.array<2xi32>, local> {
  arc.ref.copy %arg0, %arg1 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return %arg0 : !arc.ref<!hw.array<2xi32>, local>
}

// The sret buffer must not be used anywhere else.
// CHECK-LABEL: func.func @SRetUsedElsewhere
// CHECK-NEXT: %[[BUF:.+]] = arc.ref.alloc
// CHECK:      arc.ref.copy %arg0, %[[BUF]]
// CHECK-NEXT: return %arg0
func.func @SRetUsedElsewhere(%arg0: !arc.ref<!hw.array<2xi32>, local>) -> !arc.ref<!hw.array<2xi32>, local> {
  %0 = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
  arc.ref.copy %0, %arg0 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  arc.ref.copy %arg0, %0 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return %arg0 : !arc.ref<!hw.array<2xi32>, local>
}

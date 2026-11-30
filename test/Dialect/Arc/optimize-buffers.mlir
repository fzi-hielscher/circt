// RUN: circt-opt %s --arc-optimize-buffers | FileCheck %s

// A buffer that is only copied into an sret buffer before returning is
// replaced by the sret buffer.
// CHECK-LABEL: func.func @ReturnOfAlloc
// CHECK-SAME: (%[[SRET:.+]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[X:.+]]: i32)
// CHECK-NEXT: %[[C0:.+]] = arith.constant 0 : index
// CHECK-NEXT: %[[E:.+]] = arc.ref.array_element %[[SRET]][%[[C0]]]
// CHECK-NEXT: arc.ref.store %[[X]], %[[E]]
// CHECK-NEXT: return
func.func @ReturnOfAlloc(%arg0: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %x: i32) {
  %0 = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
  %c0 = arith.constant 0 : index
  %1 = arc.ref.array_element %0[%c0] : !arc.ref<!hw.array<2xi32>, local>
  arc.ref.store %x, %1 : !arc.ref<i32, local>
  arc.ref.copy %arg0, %0 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return
}

func.func private @Callee(!arc.ref<!hw.array<2xi32>, local> {arc.sret}, i32) -> i32

// A buffer that a callee writes its result to is replaced by the caller's own
// sret buffer.
// CHECK-LABEL: func.func @ReturnOfCall
// CHECK-SAME: (%[[SRET:.+]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[X:.+]]: i32)
// CHECK-NEXT: %[[Y:.+]] = call @Callee(%[[SRET]], %[[X]])
// CHECK-NEXT: return %[[Y]]
func.func @ReturnOfCall(%arg0: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %x: i32) -> i32 {
  %0 = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
  %1 = func.call @Callee(%0, %x) : (!arc.ref<!hw.array<2xi32>, local>, i32) -> i32
  arc.ref.copy %arg0, %0 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return %1 : i32
}

// Only arguments marked as sret buffers are known to be free of aliases.
// CHECK-LABEL: func.func @NoSRet
// CHECK-NEXT: %[[BUF:.+]] = arc.ref.alloc
// CHECK-NEXT: arc.ref.copy %arg0, %[[BUF]]
// CHECK-NEXT: return
func.func @NoSRet(%arg0: !arc.ref<!hw.array<2xi32>, local>) {
  %0 = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
  arc.ref.copy %arg0, %0 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return
}

// Buffers that are not freshly allocated are not replaced.
// CHECK-LABEL: func.func @ReturnOfArg
// CHECK-NEXT: arc.ref.copy %arg0, %arg1
// CHECK-NEXT: return
func.func @ReturnOfArg(%arg0: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %arg1: !arc.ref<!hw.array<2xi32>, local>) {
  arc.ref.copy %arg0, %arg1 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return
}

// The sret buffer must not be used anywhere else.
// CHECK-LABEL: func.func @SRetUsedElsewhere
// CHECK-NEXT: %[[BUF:.+]] = arc.ref.alloc
// CHECK:      arc.ref.copy %arg0, %[[BUF]]
// CHECK-NEXT: return
func.func @SRetUsedElsewhere(%arg0: !arc.ref<!hw.array<2xi32>, local> {arc.sret}) {
  %0 = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
  arc.ref.copy %0, %arg0 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  arc.ref.copy %arg0, %0 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return
}

// Aggregate values are casts of the buffers they were built in.
// CHECK-LABEL: func.func @ReturnOfFinishedBuffer
// CHECK-SAME: (%[[SRET:.+]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[X:.+]]: i32)
// CHECK-NEXT: %[[C0:.+]] = arith.constant 0 : index
// CHECK-NEXT: %[[E:.+]] = arc.ref.array_element %[[SRET]][%[[C0]]]
// CHECK-NEXT: arc.ref.store %[[X]], %[[E]]
// CHECK-NEXT: return
func.func @ReturnOfFinishedBuffer(%arg0: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %x: i32) {
  %0 = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
  %c0 = arith.constant 0 : index
  %1 = arc.ref.array_element %0[%c0] : !arc.ref<!hw.array<2xi32>, local>
  arc.ref.store %x, %1 : !arc.ref<i32, local>
  %2 = arc.ref.kind_cast %0 : !arc.ref<!hw.array<2xi32>, local> to !arc.ref<!hw.array<2xi32>, readonly>
  arc.ref.copy %arg0, %2 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, readonly>
  return
}

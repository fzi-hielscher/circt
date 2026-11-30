// RUN: arcilator %s --run --jit-entry=main --args=4,3,2,1,4,1,1,2,3,4,0,1 | FileCheck --match-full-lines %s
// REQUIRES: arcilator-jit

// End-to-end test for aggregates flowing through explicit control flow. All
// inputs, including loop bounds and array indices, are passed as arguments,
// such that LLVM can neither fold the computation nor promote the buffers to
// registers.

// Sum the elements of an array in a loop that carries a struct accumulator.
func.func @sum(%a: !hw.array<4xi16>, %n: i16) -> !hw.struct<sum: i16, count: i16> {
  %c0 = hw.constant 0 : i16
  %c1 = hw.constant 1 : i16
  %init = hw.struct_create (%c0, %c0) : !hw.struct<sum: i16, count: i16>
  cf.br ^header(%init : !hw.struct<sum: i16, count: i16>)
^header(%acc: !hw.struct<sum: i16, count: i16>):
  %count = hw.struct_extract %acc["count"] : !hw.struct<sum: i16, count: i16>
  %done = comb.icmp eq %count, %n : i16
  cf.cond_br %done, ^exit, ^body
^body:
  %idx = comb.extract %count from 0 : (i16) -> i2
  %elem = hw.array_get %a[%idx] : !hw.array<4xi16>, i2
  %sum = hw.struct_extract %acc["sum"] : !hw.struct<sum: i16, count: i16>
  %sum1 = comb.add %sum, %elem : i16
  %count1 = comb.add %count, %c1 : i16
  %acc1 = hw.struct_inject %acc["sum"], %sum1 : !hw.struct<sum: i16, count: i16>
  %acc2 = hw.struct_inject %acc1["count"], %count1 : !hw.struct<sum: i16, count: i16>
  cf.br ^header(%acc2 : !hw.struct<sum: i16, count: i16>)
^exit:
  return %acc : !hw.struct<sum: i16, count: i16>
}

// Select one of two arrays, modifying one of them on one path only.
func.func @select(%c: i1, %a: !hw.array<2xi8>, %b: !hw.array<2xi8>) -> !hw.array<2xi8> {
  cf.cond_br %c, ^bb1, ^bb2
^bb1:
  %i = hw.constant 1 : i1
  %v = hw.constant 42 : i8
  %0 = hw.array_inject %a[%i], %v : !hw.array<2xi8>, i1
  cf.br ^bb3(%0 : !hw.array<2xi8>)
^bb2:
  cf.br ^bb3(%b : !hw.array<2xi8>)
^bb3(%r: !hw.array<2xi8>):
  return %r : !hw.array<2xi8>
}

func.func @main(%a3: i16, %a2: i16, %a1: i16, %a0: i16, %n: i16, %c: i1,
                %x1: i8, %x0: i8, %y1: i8, %y0: i8, %i0: i1, %i1: i1) {
  %a = hw.array_create %a3, %a2, %a1, %a0 : i16
  %r = func.call @sum(%a, %n) : (!hw.array<4xi16>, i16) -> !hw.struct<sum: i16, count: i16>
  %sum = hw.struct_extract %r["sum"] : !hw.struct<sum: i16, count: i16>
  %count = hw.struct_extract %r["count"] : !hw.struct<sum: i16, count: i16>
  // CHECK: sum = 000a
  // CHECK-NEXT: count = 0004
  arc.sim.emit "sum", %sum : i16
  arc.sim.emit "count", %count : i16

  %x = hw.array_create %x1, %x0 : i8
  %y = hw.array_create %y1, %y0 : i8
  %true = hw.constant 1 : i1
  %notc = comb.xor %c, %true : i1
  %s0 = func.call @select(%c, %x, %y) : (i1, !hw.array<2xi8>, !hw.array<2xi8>) -> !hw.array<2xi8>
  %s1 = func.call @select(%notc, %x, %y) : (i1, !hw.array<2xi8>, !hw.array<2xi8>) -> !hw.array<2xi8>
  %s0e0 = hw.array_get %s0[%i0] : !hw.array<2xi8>, i1
  %s0e1 = hw.array_get %s0[%i1] : !hw.array<2xi8>, i1
  %s1e0 = hw.array_get %s1[%i0] : !hw.array<2xi8>, i1
  %xe1 = hw.array_get %x[%i1] : !hw.array<2xi8>, i1
  // CHECK-NEXT: s0e0 = 02
  // CHECK-NEXT: s0e1 = 2a
  // CHECK-NEXT: s1e0 = 04
  // CHECK-NEXT: xe1 = 01
  arc.sim.emit "s0e0", %s0e0 : i8
  arc.sim.emit "s0e1", %s0e1 : i8
  arc.sim.emit "s1e0", %s1e0 : i8
  arc.sim.emit "xe1", %xe1 : i8
  return
}

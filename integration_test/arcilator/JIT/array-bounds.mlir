// RUN: arcilator %s --run --jit-entry=main | FileCheck --match-full-lines %s
// REQUIRES: arcilator-jit

// Out-of-bounds array reads produce zero, and out-of-bounds writes are dropped.
// Slices extending beyond the end of the array are clamped.

// CHECK:      idx = 1
// CHECK-NEXT: get = 22
// CHECK-NEXT: nested = 44
// CHECK-NEXT: inj0 = 11
// CHECK-NEXT: inj1 = ff
// CHECK-NEXT: inj2 = 33
// CHECK-NEXT: ninj = ff
// CHECK-NEXT: slice = 22
// CHECK-NEXT: idx = 3
// CHECK-NEXT: get = 00
// CHECK-NEXT: nested = 00
// CHECK-NEXT: inj0 = 11
// CHECK-NEXT: inj1 = 22
// CHECK-NEXT: inj2 = 33
// CHECK-NEXT: ninj = 66
// CHECK-NEXT: slice = 22

hw.module @Bounds(in %idx: i2, out get: i8, out nested: i8, out inj0: i8, out inj1: i8, out inj2: i8, out ninj: i8, out slice: i8) {
  %c0 = hw.constant 0 : i2
  %c1 = hw.constant 1 : i2
  %c2 = hw.constant 2 : i2
  %f = hw.constant false
  %t = hw.constant true
  %x11 = hw.constant 0x11 : i8
  %x22 = hw.constant 0x22 : i8
  %x33 = hw.constant 0x33 : i8
  %xff = hw.constant 0xff : i8

  // Built from values, so that the arrays are not constant-folded.
  %a = hw.array_create %x33, %x22, %x11 : i8
  %get = hw.array_get %a[%idx] : !hw.array<3xi8>, i2

  %inj = hw.array_inject %a[%idx], %xff : !hw.array<3xi8>, i2
  %inj0 = hw.array_get %inj[%c0] : !hw.array<3xi8>, i2
  %inj1 = hw.array_get %inj[%c1] : !hw.array<3xi8>, i2
  %inj2 = hw.array_get %inj[%c2] : !hw.array<3xi8>, i2

  %x44 = hw.constant 0x44 : i8
  %x55 = hw.constant 0x55 : i8
  %x66 = hw.constant 0x66 : i8
  %p0 = hw.array_create %x22, %x11 : i8
  %p1 = hw.array_create %x44, %x33 : i8
  %p2 = hw.array_create %x66, %x55 : i8
  %n = hw.array_create %p2, %p1, %p0 : !hw.array<2xi8>
  %ne = hw.array_get %n[%idx] : !hw.array<3x!hw.array<2xi8>>, i2
  %nested = hw.array_get %ne[%t] : !hw.array<2xi8>, i1

  %q = hw.array_create %xff, %xff : i8
  %ninj = hw.array_inject %n[%idx], %q : !hw.array<3x!hw.array<2xi8>>, i2
  %ninj2 = hw.array_get %ninj[%c2] : !hw.array<3x!hw.array<2xi8>>, i2
  %ninjv = hw.array_get %ninj2[%t] : !hw.array<2xi8>, i1

  // Element 2 is only overwritten for idx = 2, so read element 1 of the
  // injected nested array for idx = 1 and element 2 for out-of-bounds indices.
  %ninj1 = hw.array_get %ninj[%c1] : !hw.array<3x!hw.array<2xi8>>, i2
  %ninj1v = hw.array_get %ninj1[%t] : !hw.array<2xi8>, i1
  %isOne = comb.icmp eq %idx, %c1 : i2
  %ninjOut = comb.mux %isOne, %ninj1v, %ninjv : i8

  // The slice is clamped to start at element 1 for out-of-bounds indices.
  %s = hw.array_slice %a[%idx] : (!hw.array<3xi8>) -> !hw.array<2xi8>
  %slice = hw.array_get %s[%f] : !hw.array<2xi8>, i1
  hw.output %get, %nested, %inj0, %inj1, %inj2, %ninjOut, %slice : i8, i8, i8, i8, i8, i8, i8
}

func.func @main() {
  %c1 = arith.constant 1 : i2
  %c3 = arith.constant 3 : i2
  arc.sim.instantiate @Bounds as %m {
    arc.sim.set_input %m, "idx" = %c1 : i2, !arc.sim.instance<@Bounds>
    arc.sim.step %m : !arc.sim.instance<@Bounds>
    %idx_c1 = arc.sim.get_port %m, "idx" : i2, !arc.sim.instance<@Bounds>
    arc.sim.emit "idx", %idx_c1 : i2
    %get_c1 = arc.sim.get_port %m, "get" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "get", %get_c1 : i8
    %nested_c1 = arc.sim.get_port %m, "nested" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "nested", %nested_c1 : i8
    %inj0_c1 = arc.sim.get_port %m, "inj0" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "inj0", %inj0_c1 : i8
    %inj1_c1 = arc.sim.get_port %m, "inj1" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "inj1", %inj1_c1 : i8
    %inj2_c1 = arc.sim.get_port %m, "inj2" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "inj2", %inj2_c1 : i8
    %ninj_c1 = arc.sim.get_port %m, "ninj" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "ninj", %ninj_c1 : i8
    %slice_c1 = arc.sim.get_port %m, "slice" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "slice", %slice_c1 : i8
    arc.sim.set_input %m, "idx" = %c3 : i2, !arc.sim.instance<@Bounds>
    arc.sim.step %m : !arc.sim.instance<@Bounds>
    %idx_c3 = arc.sim.get_port %m, "idx" : i2, !arc.sim.instance<@Bounds>
    arc.sim.emit "idx", %idx_c3 : i2
    %get_c3 = arc.sim.get_port %m, "get" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "get", %get_c3 : i8
    %nested_c3 = arc.sim.get_port %m, "nested" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "nested", %nested_c3 : i8
    %inj0_c3 = arc.sim.get_port %m, "inj0" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "inj0", %inj0_c3 : i8
    %inj1_c3 = arc.sim.get_port %m, "inj1" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "inj1", %inj1_c3 : i8
    %inj2_c3 = arc.sim.get_port %m, "inj2" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "inj2", %inj2_c3 : i8
    %ninj_c3 = arc.sim.get_port %m, "ninj" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "ninj", %ninj_c3 : i8
    %slice_c3 = arc.sim.get_port %m, "slice" : i8, !arc.sim.instance<@Bounds>
    arc.sim.emit "slice", %slice_c3 : i8
  }
  return
}

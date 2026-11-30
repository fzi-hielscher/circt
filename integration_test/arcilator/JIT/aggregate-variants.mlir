// RUN: arcilator %s --run --jit-entry=main --args=0x1234,0,1,2 | FileCheck --match-full-lines %s
// REQUIRES: arcilator-jit

// End-to-end test for variants stored in memory. All inputs are passed as
// arguments, such that LLVM cannot fold the computation.

!V = !sim.variant<num: i16, pair: !hw.struct<x: i8, y: i32>, flag: i1>

func.func @make(%sel: i2, %v: i16) -> !V {
  %c0 = hw.constant 0 : i2
  %c1 = hw.constant 1 : i2
  %is0 = comb.icmp eq %sel, %c0 : i2
  %is1 = comb.icmp eq %sel, %c1 : i2
  cf.cond_br %is0, ^num, ^other
^num:
  %0 = sim.variant_create "num", %v : !V
  cf.br ^exit(%0 : !V)
^other:
  cf.cond_br %is1, ^pair, ^none
^pair:
  %x = comb.extract %v from 0 : (i16) -> i8
  %y = comb.concat %v, %v : i16, i16
  %s = hw.struct_create (%x, %y) : !hw.struct<x: i8, y: i32>
  %1 = sim.variant_create "pair", %s : !V
  cf.br ^exit(%1 : !V)
^none:
  %2 = sim.valueless_variant : !V
  cf.br ^exit(%2 : !V)
^exit(%r: !V):
  return %r : !V
}

func.func @show(%v: !V) {
  %isNum = sim.variant_contains "num", %v : !V
  %isPair = sim.variant_contains "pair", %v : !V
  %isNone = sim.variant_is_valueless %v : !V
  arc.sim.emit "num", %isNum : i1
  arc.sim.emit "pair", %isPair : i1
  arc.sim.emit "none", %isNone : i1
  scf.if %isNum {
    %n = sim.variant_extract %v["num"] : !V
    arc.sim.emit "value", %n : i16
  }
  scf.if %isPair {
    %p = sim.variant_extract %v["pair"] : !V
    %x = hw.struct_extract %p["x"] : !hw.struct<x: i8, y: i32>
    %y = hw.struct_extract %p["y"] : !hw.struct<x: i8, y: i32>
    arc.sim.emit "x", %x : i8
    arc.sim.emit "y", %y : i32
  }
  return
}

func.func @main(%v: i16, %s0: i2, %s1: i2, %s2: i2) {
  %a = func.call @make(%s0, %v) : (i2, i16) -> !V
  %b = func.call @make(%s1, %v) : (i2, i16) -> !V
  %c = func.call @make(%s2, %v) : (i2, i16) -> !V
  // CHECK:      num = 1
  // CHECK-NEXT: pair = 0
  // CHECK-NEXT: none = 0
  // CHECK-NEXT: value = 1234
  func.call @show(%a) : (!V) -> ()
  // CHECK-NEXT: num = 0
  // CHECK-NEXT: pair = 1
  // CHECK-NEXT: none = 0
  // CHECK-NEXT: x = 34
  // CHECK-NEXT: y = 12341234
  func.call @show(%b) : (!V) -> ()
  // CHECK-NEXT: num = 0
  // CHECK-NEXT: pair = 0
  // CHECK-NEXT: none = 1
  func.call @show(%c) : (!V) -> ()
  return
}

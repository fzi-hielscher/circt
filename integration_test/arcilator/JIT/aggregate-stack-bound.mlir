// RUN: arcilator %s --run --jit-entry=main | FileCheck --match-full-lines %s
// REQUIRES: arcilator-jit

// A loop that modifies an aggregate in every iteration allocates a new buffer
// per iteration. These buffers must reuse the same stack slot. Otherwise this
// test runs out of stack space.
//
// The loop writes and reads array elements at dynamic indices, such that LLVM
// cannot promote the array to registers or fold the loop away. Iteration `k`
// stores the running sum `k * (k + 1) / 2` in element `k % 64`.

!S = !hw.struct<count: i32, data: !hw.array<64xi32>>

func.func @sum(%n: i32) -> i32 {
  %c0 = hw.constant 0 : i32
  %c1 = hw.constant 1 : i32
  %i1 = hw.constant 1 : i6
  %zero = hw.aggregate_constant [0 : i32, [0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32]] : !S
  cf.br ^header(%zero : !S)
^header(%s: !S):
  %count = hw.struct_extract %s["count"] : !S
  %done = comb.icmp eq %count, %n : i32
  cf.cond_br %done, ^exit, ^body
^body:
  %data = hw.struct_extract %s["data"] : !S
  %idx = comb.extract %count from 0 : (i32) -> i6
  %prevIdx = comb.sub %idx, %i1 : i6
  %prev = hw.array_get %data[%prevIdx] : !hw.array<64xi32>, i6
  %value = comb.add %prev, %count : i32
  %data1 = hw.array_inject %data[%idx], %value : !hw.array<64xi32>, i6
  %count1 = comb.add %count, %c1 : i32
  %s1 = hw.struct_create (%count1, %data1) : !S
  cf.br ^header(%s1 : !S)
^exit:
  %final = hw.struct_extract %s["data"] : !S
  %lastIdx = comb.extract %n from 0 : (i32) -> i6
  %lastIdx1 = comb.sub %lastIdx, %i1 : i6
  %last = hw.array_get %final[%lastIdx1] : !hw.array<64xi32>, i6
  return %last : i32
}

func.func @main() {
  %n = hw.constant 1000000 : i32
  %r = func.call @sum(%n) : (i32) -> i32
  // CHECK: sum = 6a4ae6e0
  arc.sim.emit "sum", %r : i32
  return
}

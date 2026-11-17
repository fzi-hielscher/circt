// RUN: circt-opt --arc-merge-ifs %s | FileCheck %s

func.func private @Blocker()

// CHECK-LABEL: func.func @DontMoveUnusedOps
func.func @DontMoveUnusedOps(%arg0: !arc.ref<i42, state>) {
  // CHECK-NEXT: arc.ref.load %arg0 : !arc.ref<i42, state>
  arc.ref.load %arg0 : !arc.ref<i42, state>
  // CHECK-NEXT: hw.constant false
  hw.constant false
  // CHECK-NEXT: hw.constant true
  hw.constant true
  return
}

// CHECK-LABEL: func.func @SinkReads
func.func @SinkReads(%arg0: !arc.ref<i42, state>, %arg1: !arc.ref<i42, state>, %arg2: i1) {
  %0 = arc.ref.load %arg0 : !arc.ref<i42, state>
  %1 = arc.ref.load %arg1 : !arc.ref<i42, state>
  // CHECK-NEXT: hw.constant false
  hw.constant false
  // CHECK-NEXT: scf.if
  scf.if %arg2 {
    // CHECK-NEXT: hw.constant true
    hw.constant true
    // CHECK-NEXT: arc.ref.load
    // CHECK-NEXT: arc.ref.load
    // CHECK-NEXT: comb.xor
    comb.xor %0, %1 : i42
  }
  return
}

// CHECK-LABEL: func.func @MoveReads
func.func @MoveReads(%arg0: !arc.ref<i42, state>, %arg1: !arc.ref<i42, state>, %arg2: i1) {
  %0 = arc.ref.load %arg0 : !arc.ref<i42, state>
  %1 = arc.ref.load %arg1 : !arc.ref<i42, state>
  // CHECK-NEXT: hw.constant false
  hw.constant false
  // CHECK-NEXT: arc.ref.load
  // CHECK-NEXT: arc.ref.load
  // CHECK-NEXT: scf.if
  scf.if %arg2 {
    comb.xor %0, %1 : i42
  }
  comb.xor %0, %1 : i42
  return
}

// CHECK-LABEL: func.func @SinkAndMoveReads
func.func @SinkAndMoveReads(%arg0: !arc.ref<i42, state>, %arg1: !arc.ref<i42, state>, %arg2: i1, %arg3: i1) {
  %0 = arc.ref.load %arg0 {a} : !arc.ref<i42, state>
  %1 = arc.ref.load %arg0 {b} : !arc.ref<i42, state>
  %2 = arc.ref.load %arg0 {c} : !arc.ref<i42, state>
  %3 = arc.ref.load %arg1 {x} : !arc.ref<i42, state>
  %4 = arc.ref.load %arg1 {y} : !arc.ref<i42, state>
  %5 = arc.ref.load %arg1 {z} : !arc.ref<i42, state>
  // CHECK-NEXT: scf.if
  scf.if %arg2 {
    // CHECK-NEXT: hw.constant false
    hw.constant false
    // CHECK-NEXT: arc.ref.load %arg0 {a}
    // CHECK-NEXT: arc.ref.load %arg1 {x}
    // CHECK-NEXT: comb.xor
    comb.xor %0, %3 : i42
  }
  // CHECK-NEXT: }
  // CHECK-NEXT: arc.ref.load %arg0 {b}
  // CHECK-NEXT: arc.ref.load %arg1 {y}
  // CHECK-NEXT: scf.if
  scf.if %arg3 {
    // CHECK-NEXT: hw.constant false
    hw.constant false
    // CHECK-NEXT: comb.xor
    comb.xor %1, %4 : i42
  }
  // CHECK-NEXT: }
  // CHECK-NEXT: arc.ref.load %arg0 {c}
  // CHECK-NEXT: arc.ref.load %arg1 {z}
  // CHECK-NEXT: comb.xor
  comb.xor %1, %2, %4, %5 : i42
  return
}

// CHECK-LABEL: func.func @WriteBlocksReadMove
func.func @WriteBlocksReadMove(
  %arg0: !arc.ref<i42, state>,
  %arg1: !arc.ref<i42, state>,
  %arg2: !arc.ref<i42, state>,
  %arg3: !arc.ref<i42, state>,
  %arg4: i1,
  %arg5: i42
) {
  %0 = arc.ref.load %arg0 {blocked} : !arc.ref<i42, state>
  %1 = arc.ref.load %arg1 {free} : !arc.ref<i42, state>
  %2 = arc.ref.load %arg2 {blocked} : !arc.ref<i42, state>
  %3 = arc.ref.load %arg3 {free} : !arc.ref<i42, state>
  // CHECK-NEXT: hw.constant false
  hw.constant false
  // CHECK-NEXT: arc.ref.load %arg0 {blocked}
  // CHECK-NEXT: arc.ref.load %arg2 {blocked}
  // CHECK-NEXT: scf.if
  scf.if %arg4 {
    // CHECK-NEXT: arc.ref.store
    // CHECK-NEXT: arc.ref.store
    arc.ref.store %arg5, %arg0 : !arc.ref<i42, state>
    arc.ref.store %arg5, %arg2 : !arc.ref<i42, state>
  }
  // CHECK-NEXT: }
  // CHECK-NEXT: arc.ref.load %arg1 {free}
  // CHECK-NEXT: arc.ref.load %arg3 {free}
  // CHECK-NEXT: comb.xor
  comb.xor %0, %1, %2, %3 : i42
  return
}

// CHECK-LABEL: func.func @MovedOpsRetainOrder
func.func @MovedOpsRetainOrder(%arg0: i42, %arg1: i1) {
  // CHECK-NEXT: hw.constant false {ka}
  // CHECK-NEXT: hw.constant false {kb}
  // CHECK-NEXT: hw.constant false {kc}
  // CHECK-NEXT: comb.xor {{%.+}} {a0}
  // CHECK-NEXT: comb.xor {{%.+}} {a1}
  // CHECK-NEXT: comb.xor {{%.+}} {b0}
  // CHECK-NEXT: comb.xor {{%.+}} {b1}
  // CHECK-NEXT: comb.xor {{%.+}} {c0}
  // CHECK-NEXT: comb.xor {{%.+}} {c1}
  %a0 = comb.xor %arg0 {a0} : i42
  %a1 = comb.xor %a0 {a1} : i42
  hw.constant false {ka}
  %b0 = comb.xor %arg0 {b0} : i42
  %b1 = comb.xor %b0 {b1} : i42
  hw.constant false {kb}
  %c0 = comb.xor %arg0 {c0} : i42
  %c1 = comb.xor %c0 {c1} : i42
  hw.constant false {kc}
  // CHECK-NEXT: scf.if
  scf.if %arg1 {
    comb.xor %a1 {ia} : i42
    comb.xor %b1 {ib} : i42
    comb.xor %c1 {ic} : i42
  }
  comb.xor %a1 {xa} : i42
  comb.xor %b1 {xb} : i42
  comb.xor %c1 {xc} : i42
  return
}

// CHECK-LABEL: func.func @MergeAdjacentIfs
func.func @MergeAdjacentIfs(%arg0: i1, %arg1: i1) {
  // CHECK-NEXT: scf.if %arg0 {
  // CHECK-NEXT:   hw.constant false {a}
  // CHECK-NEXT:   hw.constant false {b}
  // CHECK-NEXT: }
  scf.if %arg0 {
    hw.constant false {a}
  }
  scf.if %arg0 {
    hw.constant false {b}
  }
  // CHECK-NEXT: scf.if %arg1 {
  // CHECK-NEXT:   hw.constant false {c}
  // CHECK-NEXT: }
  scf.if %arg1 {
    hw.constant false {c}
  }
  return
}

// CHECK-LABEL: func.func @MergeIfsAcrossOps
func.func @MergeIfsAcrossOps(
  %arg0: i1,
  %arg1: !arc.ref<i42, state>,
  %arg2: !arc.ref<i42, state>,
  %arg3: i42
) {
  // CHECK-NEXT: arc.ref.load
  // CHECK-NEXT: arc.ref.store
  // CHECK-NEXT: arc.ref.load
  // CHECK-NEXT: arc.ref.store
  // CHECK-NEXT: scf.if %arg0 {
  // CHECK-NEXT:   hw.constant false {a}
  // CHECK-NEXT:   hw.constant false {b}
  // CHECK-NEXT: }
  scf.if %arg0 {
    hw.constant false {a}
  }
  arc.ref.load %arg1 : !arc.ref<i42, state>
  arc.ref.store %arg3, %arg1 : !arc.ref<i42, state>
  arc.ref.load %arg2 : !arc.ref<i42, state>
  arc.ref.store %arg3, %arg2 : !arc.ref<i42, state>
  scf.if %arg0 {
    hw.constant false {b}
  }
  return
}

// CHECK-LABEL: func.func @DontMergeIfsAcrossSideEffects
func.func @DontMergeIfsAcrossSideEffects(
  %arg0: i1,
  %arg1: !arc.ref<i42, state>,
  %arg2: !arc.ref<i42, state>,
  %arg3: i42
) {
  // CHECK-NEXT: scf.if %arg0 {
  // CHECK-NEXT:   hw.constant false {a}
  // CHECK-NEXT:   func.call @Blocker() {blockerA}
  // CHECK-NEXT:   hw.constant false {b}
  // CHECK-NEXT: }
  scf.if %arg0 {
    hw.constant false {a}
    func.call @Blocker() {blockerA} : () -> ()
  }
  scf.if %arg0 {
    hw.constant false {b}
  }
  // CHECK-NEXT: call @Blocker() {cantMoveAcrossA}
  call @Blocker() {cantMoveAcrossA} : () -> ()
  // CHECK-NEXT: scf.if %arg0 {
  // CHECK-NEXT:   hw.constant false {c}
  // CHECK-NEXT:   arc.ref.store %arg3, %arg1 {blockerB}
  // CHECK-NEXT:   hw.constant false {d}
  // CHECK-NEXT: }
  scf.if %arg0 {
    hw.constant false {c}
    arc.ref.store %arg3, %arg1 {blockerB} : !arc.ref<i42, state>
  }
  scf.if %arg0 {
    hw.constant false {d}
  }
  // CHECK-NEXT: arc.ref.load %arg1 {cantMoveAcrossB}
  arc.ref.load %arg1 {cantMoveAcrossB} : !arc.ref<i42, state>
  // CHECK-NEXT: scf.if %arg0 {
  // CHECK-NEXT:   hw.constant false {e}
  // CHECK-NEXT:   arc.ref.store %arg3, %arg2 {blockerC}
  // CHECK-NEXT:   hw.constant false {f}
  // CHECK-NEXT: }
  scf.if %arg0 {
    hw.constant false {e}
    arc.ref.store %arg3, %arg2 {blockerC} : !arc.ref<i42, state>
  }
  scf.if %arg0 {
    hw.constant false {f}
  }
  // CHECK-NEXT: arc.ref.load %arg2 {cantMoveAcrossC}
  arc.ref.load %arg2 {cantMoveAcrossC} : !arc.ref<i42, state>
  // CHECK-NEXT: scf.if %arg0 {
  // CHECK-NEXT:   hw.constant false {g}
  // CHECK-NEXT: }
  scf.if %arg0 {
    hw.constant false {g}
  }
  return
}

// CHECK-LABEL: func.func @MergeNestedIfs
func.func @MergeNestedIfs(%arg0: i42, %arg1: i1, %arg2: i1) {
  // CHECK-NEXT: scf.if %arg1 {
  // CHECK-NEXT:   hw.constant false {a}
  // CHECK-NEXT:   hw.constant false {b}
  // CHECK-NEXT:   hw.constant false {c}
  // CHECK-NEXT:   scf.if %arg2 {
  // CHECK-NEXT:     hw.constant false {x}
  // CHECK-NEXT:     hw.constant false {y}
  // CHECK-NEXT:   }
  // CHECK-NEXT:   hw.constant false {d}
  // CHECK-NEXT: }
  scf.if %arg1 {
    hw.constant false {a}
    scf.if %arg2 {
      hw.constant false {x}
    }
    hw.constant false {b}
  }
  scf.if %arg1 {
    hw.constant false {c}
    scf.if %arg2 {
      hw.constant false {y}
    }
    hw.constant false {d}
  }
  return
}

// Check that ops containing a write aren't sunk
// CHECK-LABEL: func.func @DontNestWrites
func.func @DontNestWrites(%arg0: !arc.ref<i1, state>, %arg1: i1, %arg2: i1) {
  // We just want to check that the first if hasn't been moved into the second
  // CHECK-NEXT:  {{%.+}} = scf.if %arg1 -> (i1) {
  // CHECK:  } else {
  // CHECK:  }
  // CHECK-NEXT:  scf.if %arg2 {
  // CHECK:  }
  // CHECK-NEXT:  return

  %1 = scf.if %arg1 -> (i1) {
    %0 = hw.constant true
    arc.ref.store %0, %arg0 : !arc.ref<i1, state>
    scf.yield %0 : i1
  } else {
    %0 = hw.constant false
    scf.yield %0 : i1
  }
  scf.if %arg2 {
    %0 = comb.or %1, %1 : i1
  }
  return
}

// Accesses through views of a reference are attributed to the root reference.
// A write to one array element blocks moving a read of another element.
// CHECK-LABEL: func.func @ViewsShareRoot
func.func @ViewsShareRoot(%arg0: !arc.ref<!hw.array<2xi42>, state>, %arg1: i1, %arg2: i42) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = arc.ref.array_element %arg0[%c0] : !arc.ref<!hw.array<2xi42>, state>
  %1 = arc.ref.array_element %arg0[%c1] : !arc.ref<!hw.array<2xi42>, state>
  // CHECK: [[READ:%.+]] = arc.ref.load {{%.+}} {blocked}
  // CHECK: scf.if %arg1 {
  // CHECK: arc.ref.store %arg2
  // CHECK: comb.xor [[READ]], [[READ]]
  %2 = arc.ref.load %0 {blocked} : !arc.ref<i42, state>
  scf.if %arg1 {
    arc.ref.store %arg2, %1 : !arc.ref<i42, state>
  }
  comb.xor %2, %2 : i42
  return
}

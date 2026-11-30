// RUN: circt-opt %s --arc-insert-ref-deallocs | FileCheck %s

!A = !hw.array<2xi8>

// CHECK-LABEL: func.func @Unused
// CHECK-NEXT: [[A:%.+]] = arc.ref.alloc
// CHECK-NEXT: arc.ref.dealloc [[A]]
// CHECK-NEXT: return
func.func @Unused() {
  %0 = arc.ref.alloc : !arc.ref<!A, local>
  return
}

// The buffer dies after the last use of any of its views.
// CHECK-LABEL: func.func @StraightLine
// CHECK-NEXT: [[A:%.+]] = arc.ref.alloc
// CHECK-NEXT: arc.ref.copy [[A]], %arg0
// CHECK-NEXT: arith.constant
// CHECK-NEXT: [[E:%.+]] = arc.ref.array_element [[A]]
// CHECK-NEXT: arc.ref.load [[E]]
// CHECK-NEXT: arc.ref.dealloc [[A]]
// CHECK-NEXT: comb.add
func.func @StraightLine(%arg0: !arc.ref<!A, local>) -> i8 {
  %0 = arc.ref.alloc : !arc.ref<!A, local>
  arc.ref.copy %0, %arg0 : !arc.ref<!A, local>, !arc.ref<!A, local>
  %c0 = arith.constant 0 : index
  %1 = arc.ref.array_element %0[%c0] : !arc.ref<!A, local>
  %2 = arc.ref.load %1 : !arc.ref<i8, local>
  %3 = comb.add %2, %2 : i8
  return %3 : i8
}

// Both buffers live as long as the selected reference.
// CHECK-LABEL: func.func @Select
// CHECK-DAG:  [[A:%.+]] = arc.ref.alloc
// CHECK-DAG:  [[B:%.+]] = arc.ref.alloc
// CHECK:      arc.ref.load
// CHECK-DAG:  arc.ref.dealloc [[A]]
// CHECK-DAG:  arc.ref.dealloc [[B]]
// CHECK:      return
func.func @Select(%arg0: i1, %arg1: !arc.ref<!A, local>) -> !A {
  %0 = arc.ref.alloc : !arc.ref<!A, local>
  %1 = arc.ref.alloc : !arc.ref<!A, local>
  arc.ref.copy %0, %arg1 : !arc.ref<!A, local>, !arc.ref<!A, local>
  arc.ref.copy %1, %arg1 : !arc.ref<!A, local>, !arc.ref<!A, local>
  %2 = arith.select %arg0, %0, %1 : !arc.ref<!A, local>
  %3 = arc.ref.load %2 : !arc.ref<!A, local>
  return %3 : !A
}

func.func private @Callee(!arc.ref<!A, local> {arc.sret})

// A buffer passed to a call is only accessed during the call.
// CHECK-LABEL: func.func @Call
// CHECK-NEXT: [[A:%.+]] = arc.ref.alloc
// CHECK-NEXT: call @Callee([[A]])
// CHECK-NEXT: arc.ref.load [[A]]
// CHECK-NEXT: arc.ref.dealloc [[A]]
func.func @Call() -> !A {
  %0 = arc.ref.alloc : !arc.ref<!A, local>
  func.call @Callee(%0) : (!arc.ref<!A, local>) -> ()
  %1 = arc.ref.load %0 : !arc.ref<!A, local>
  return %1 : !A
}

func.func private @StateCallee(!arc.ref<!A, local>, !arc.context) -> !arc.ref<!A, state>

// References of other kinds returned by calls are not aliases of the buffers
// passed to the call.
// CHECK-LABEL: func.func @CallReturningState
// CHECK-NEXT: [[A:%.+]] = arc.ref.alloc
// CHECK-NEXT: [[S:%.+]] = call @StateCallee([[A]], %arg0)
// CHECK-NEXT: arc.ref.dealloc [[A]]
// CHECK-NEXT: arc.ref.load [[S]]
func.func @CallReturningState(%arg0: !arc.context) -> !A {
  %0 = arc.ref.alloc : !arc.ref<!A, local>
  %1 = func.call @StateCallee(%0, %arg0) : (!arc.ref<!A, local>, !arc.context) -> !arc.ref<!A, state>
  %2 = arc.ref.load %1 : !arc.ref<!A, state>
  return %2 : !A
}

// Uses in nested regions keep the buffer alive until after the region op.
// CHECK-LABEL: func.func @NestedUse
// CHECK-NEXT: [[A:%.+]] = arc.ref.alloc
// CHECK-NEXT: scf.if
// CHECK-NEXT:   arc.ref.copy [[A]], %arg1
// CHECK-NEXT: }
// CHECK-NEXT: arc.ref.dealloc [[A]]
func.func @NestedUse(%arg0: i1, %arg1: !arc.ref<!A, local>) {
  %0 = arc.ref.alloc : !arc.ref<!A, local>
  scf.if %arg0 {
    arc.ref.copy %0, %arg1 : !arc.ref<!A, local>, !arc.ref<!A, local>
  }
  return
}

// CHECK-LABEL: func.func @AllocInRegion
// CHECK-NEXT: scf.if
// CHECK-NEXT:   [[A:%.+]] = arc.ref.alloc
// CHECK-NEXT:   arc.ref.copy [[A]], %arg1
// CHECK-NEXT:   arc.ref.dealloc [[A]]
// CHECK-NEXT: }
func.func @AllocInRegion(%arg0: i1, %arg1: !arc.ref<!A, local>) {
  scf.if %arg0 {
    %0 = arc.ref.alloc : !arc.ref<!A, local>
    arc.ref.copy %0, %arg1 : !arc.ref<!A, local>, !arc.ref<!A, local>
  }
  return
}

// Merged references get a slot in the entry block. The incoming values are
// copied into it on every edge, splitting edges as needed.
// CHECK-LABEL: func.func @Branch
// CHECK-NEXT:   [[SLOT:%.+]] = arc.ref.alloc
// CHECK-NEXT:   [[A:%.+]] = arc.ref.alloc
// CHECK-NEXT:   arc.ref.copy [[A]], %arg1
// CHECK-NEXT:   cf.cond_br %arg0, ^[[TRUE:.+]], ^[[FALSE:.+]]
// CHECK-NEXT: ^[[FALSE]]:
// CHECK-NEXT:   arc.ref.dealloc [[A]]
// CHECK-NEXT:   arc.ref.copy [[SLOT]], %arg2
// CHECK-NEXT:   cf.br ^[[MERGE:.+]]([[SLOT]] : !arc.ref<!hw.array<2xi8>, local>)
// CHECK-NEXT: ^[[TRUE]]:
// CHECK-NEXT:   arc.ref.copy [[SLOT]], [[A]]
// CHECK-NEXT:   arc.ref.dealloc [[A]]
// CHECK-NEXT:   cf.br ^[[MERGE]]([[SLOT]] : !arc.ref<!hw.array<2xi8>, local>)
// CHECK-NEXT: ^[[MERGE]]([[ARG:%.+]]: !arc.ref<!hw.array<2xi8>, local>):
// CHECK-NEXT:   arc.ref.load [[ARG]]
// CHECK-NEXT:   arc.ref.dealloc [[SLOT]]
// CHECK-NEXT:   return
func.func @Branch(%arg0: i1, %arg1: !arc.ref<!A, local>, %arg2: !arc.ref<!A, local>) -> !A {
  %0 = arc.ref.alloc : !arc.ref<!A, local>
  arc.ref.copy %0, %arg1 : !arc.ref<!A, local>, !arc.ref<!A, local>
  cf.cond_br %arg0, ^bb1(%0 : !arc.ref<!A, local>), ^bb1(%arg2 : !arc.ref<!A, local>)
^bb1(%1: !arc.ref<!A, local>):
  %2 = arc.ref.load %1 : !arc.ref<!A, local>
  return %2 : !A
}

// The buffer dies at the start of a successor where it is no longer live.
// CHECK-LABEL: func.func @DivergentLiveness
// CHECK:      [[A:%.+]] = arc.ref.alloc
// CHECK:      cf.cond_br %arg0, ^[[BB1:.+]], ^[[BB2:.+]]
// CHECK:      ^[[BB1]]:
// CHECK-NEXT:   arc.ref.load [[A]]
// CHECK-NEXT:   arc.ref.dealloc [[A]]
// CHECK-NEXT:   return
// CHECK:      ^[[BB2]]:
// CHECK-NEXT:   arc.ref.dealloc [[A]]
// CHECK-NEXT:   arc.ref.load %arg1
func.func @DivergentLiveness(%arg0: i1, %arg1: !arc.ref<!A, local>) -> !A {
  %0 = arc.ref.alloc : !arc.ref<!A, local>
  arc.ref.copy %0, %arg1 : !arc.ref<!A, local>, !arc.ref<!A, local>
  cf.cond_br %arg0, ^bb1, ^bb2
^bb1:
  %1 = arc.ref.load %0 : !arc.ref<!A, local>
  return %1 : !A
^bb2:
  %2 = arc.ref.load %arg1 : !arc.ref<!A, local>
  return %2 : !A
}

// Iteration arguments get slots, allocated right before the loop. Values
// forwarded from one iteration argument to another are copied through
// temporary buffers.
// CHECK-LABEL: func.func @Swap
// CHECK:        arith.constant 1
// CHECK-NEXT:   [[SA:%.+]] = arc.ref.alloc
// CHECK-NEXT:   [[SB:%.+]] = arc.ref.alloc
// CHECK-NEXT:   arc.ref.copy [[SA]], %arg0
// CHECK-NEXT:   arc.ref.copy [[SB]], %arg1
// CHECK-NEXT:   [[R:%.+]]:2 = scf.for {{.*}} iter_args([[A:%.+]] = [[SA]], [[B:%.+]] = [[SB]])
// CHECK-NEXT:     [[T0:%.+]] = arc.ref.alloc
// CHECK-NEXT:     arc.ref.copy [[T0]], [[B]]
// CHECK-NEXT:     [[T1:%.+]] = arc.ref.alloc
// CHECK-NEXT:     arc.ref.copy [[T1]], [[A]]
// CHECK-NEXT:     arc.ref.copy [[SA]], [[T0]]
// CHECK-NEXT:     arc.ref.dealloc [[T0]]
// CHECK-NEXT:     arc.ref.copy [[SB]], [[T1]]
// CHECK-NEXT:     arc.ref.dealloc [[T1]]
// CHECK-NEXT:     scf.yield [[SA]], [[SB]]
// CHECK-NEXT:   }
// CHECK-NEXT:   arc.ref.dealloc [[SB]]
// CHECK-NEXT:   arc.ref.load [[R]]#0
// CHECK-NEXT:   arc.ref.dealloc [[SA]]
func.func @Swap(%arg0: !arc.ref<!A, local>, %arg1: !arc.ref<!A, local>, %n: index) -> !A {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %arg0, %b = %arg1) -> (!arc.ref<!A, local>, !arc.ref<!A, local>) {
    scf.yield %b, %a : !arc.ref<!A, local>, !arc.ref<!A, local>
  }
  %1 = arc.ref.load %0#0 : !arc.ref<!A, local>
  return %1 : !A
}

// CHECK-LABEL: arc.model @Model
// CHECK:      [[A:%.+]] = arc.ref.alloc
// CHECK-NEXT: arc.ref.copy [[A]], {{%.+}}
// CHECK-NEXT: arc.ref.copy {{%.+}}, [[A]]
// CHECK-NEXT: arc.ref.dealloc [[A]]
arc.model @Model io !hw.modty<> {
^bb0(%arg0: !arc.context):
  %0 = arc.alloc_state : !arc.ref<!A, state>
  %1 = arc.ref.alloc : !arc.ref<!A, local>
  arc.ref.copy %1, %0 : !arc.ref<!A, local>, !arc.ref<!A, state>
  arc.ref.copy %0, %1 : !arc.ref<!A, state>, !arc.ref<!A, local>
}

// References to the model state merged by control flow are not given slots,
// since they point into memory not owned by the function.
// CHECK-LABEL: func.func @StateMerge
// CHECK-NEXT:   [[R:%.+]] = scf.if %arg0 -> (!arc.ref<!hw.array<2xi8>, state>) {
// CHECK-NEXT:     scf.yield %arg1
// CHECK-NEXT:   } else {
// CHECK-NEXT:     scf.yield %arg2
// CHECK-NEXT:   }
// CHECK-NEXT:   arc.ref.zero [[R]]
// CHECK-NEXT:   return
func.func @StateMerge(%arg0: i1, %arg1: !arc.ref<!A, state>, %arg2: !arc.ref<!A, state>) {
  %0 = scf.if %arg0 -> !arc.ref<!A, state> {
    scf.yield %arg1 : !arc.ref<!A, state>
  } else {
    scf.yield %arg2 : !arc.ref<!A, state>
  }
  arc.ref.zero %0 : !arc.ref<!A, state>
  return
}

// A buffer forwarded to an unused block argument dies on the edge.
// CHECK-LABEL: func.func @UnusedBlockArg
// CHECK-NEXT:   [[SLOT:%.+]] = arc.ref.alloc
// CHECK-NEXT:   arc.ref.copy [[SLOT]], %arg0
// CHECK-NEXT:   cf.br ^[[BB1:.+]]([[SLOT]] : !arc.ref<!hw.array<2xi8>, local>)
// CHECK-NEXT: ^[[BB1]]({{%.+}}: !arc.ref<!hw.array<2xi8>, local>):
// CHECK-NEXT:   arc.ref.dealloc [[SLOT]]
// CHECK-NEXT:   return
func.func @UnusedBlockArg(%arg0: !arc.ref<!A, local>) {
  cf.br ^bb1(%arg0 : !arc.ref<!A, local>)
^bb1(%0: !arc.ref<!A, local>):
  return
}

// The slot of a block argument is placed in the immediate dominator of the
// merging block, not in the entry block, so paths that bypass the merge never
// allocate it.
// CHECK-LABEL: func.func @SlotInDominator
// CHECK-NEXT:   cf.cond_br %arg0, ^[[DIAMOND:.+]], ^[[EXIT:.+]]
// CHECK-NEXT: ^[[DIAMOND]]:
// CHECK-NEXT:   [[SLOT:%.+]] = arc.ref.alloc
// CHECK-NEXT:   [[SLOTV:%.+]] = arc.ref.kind_cast [[SLOT]]
// CHECK-NEXT:   cf.cond_br %arg1
// CHECK:        arc.ref.copy [[SLOT]], %arg3
// CHECK-NEXT:   cf.br ^[[MERGE:.+]]([[SLOTV]] :
// CHECK:        arc.ref.copy [[SLOT]], %arg2
// CHECK-NEXT:   cf.br ^[[MERGE]]([[SLOTV]] :
// CHECK:      ^[[MERGE]]
// CHECK:        arc.ref.load
// CHECK-NEXT:   arc.ref.dealloc [[SLOT]]
// CHECK-NEXT:   return
// CHECK:      ^[[EXIT]]:
// CHECK-NOT:    arc.ref.dealloc
// CHECK:        return
func.func @SlotInDominator(%c: i1, %d: i1, %a: !arc.ref<!A, readonly>, %b: !arc.ref<!A, readonly>) -> i8 {
  cf.cond_br %c, ^diamond, ^exit
^diamond:
  cf.cond_br %d, ^merge(%a : !arc.ref<!A, readonly>), ^merge(%b : !arc.ref<!A, readonly>)
^merge(%m: !arc.ref<!A, readonly>):
  %c0 = arith.constant 0 : index
  %e = arc.ref.array_element %m[%c0] : !arc.ref<!A, readonly>
  %r = arc.ref.load %e : !arc.ref<i8, readonly>
  return %r : i8
^exit:
  %z = arith.constant 0 : i8
  return %z : i8
}

// The slot of an `scf.if` is placed right before the op. Inside a loop, it is
// allocated and deallocated in every iteration.
// CHECK-LABEL: func.func @SlotInLoop
// CHECK:        scf.for
// CHECK-NEXT:     [[SLOT:%.+]] = arc.ref.alloc
// CHECK-NEXT:     [[SLOTV:%.+]] = arc.ref.kind_cast [[SLOT]]
// CHECK-NEXT:     scf.if
// CHECK:          arc.ref.load
// CHECK-NEXT:     arc.ref.dealloc [[SLOT]]
// CHECK-NEXT:     arith.addi
// CHECK-NEXT:     scf.yield
func.func @SlotInLoop(%n: index, %c: i1, %a: !arc.ref<!A, readonly>, %b: !arc.ref<!A, readonly>) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i8
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> i8 {
    %m = scf.if %c -> !arc.ref<!A, readonly> {
      scf.yield %a : !arc.ref<!A, readonly>
    } else {
      scf.yield %b : !arc.ref<!A, readonly>
    }
    %e = arc.ref.array_element %m[%c0] : !arc.ref<!A, readonly>
    %v = arc.ref.load %e : !arc.ref<i8, readonly>
    %s = arith.addi %acc, %v : i8
    scf.yield %s : i8
  }
  return %sum : i8
}

// The region arguments of `scf.while` get slots. The "before" arguments are fed
// by the initial values and the "after" region; the "after" arguments and
// results by the condition.
// CHECK-LABEL: func.func @While
// CHECK-NEXT:   [[SB:%.+]] = arc.ref.alloc
// CHECK-NEXT:   [[SA:%.+]] = arc.ref.alloc
// CHECK-NEXT:   arc.ref.copy [[SB]], %arg0
// CHECK-NEXT:   [[R:%.+]] = scf.while ([[B:%.+]] = [[SB]])
// CHECK-NEXT:     arc.ref.copy [[SA]], [[B]]
// CHECK-NEXT:     scf.condition(%arg1) [[SA]]
// CHECK-NEXT:   } do {
// CHECK-NEXT:   ^bb0([[A:%.+]]: !arc.ref<!hw.array<2xi8>, local>):
// CHECK-NEXT:     [[T:%.+]] = arc.ref.alloc
// CHECK-NEXT:     arc.ref.copy [[T]], [[A]]
// CHECK-NEXT:     arc.ref.copy [[SB]], [[T]]
// CHECK-NEXT:     arc.ref.dealloc [[T]]
// CHECK-NEXT:     scf.yield [[SB]]
// CHECK-NEXT:   }
// CHECK-NEXT:   arc.ref.dealloc [[SB]]
// CHECK-NEXT:   arc.ref.load [[R]]
// CHECK-NEXT:   arc.ref.dealloc [[SA]]
func.func @While(%arg0: !arc.ref<!A, local>, %c: i1) -> !A {
  %0 = scf.while (%a = %arg0) : (!arc.ref<!A, local>) -> !arc.ref<!A, local> {
    scf.condition(%c) %a : !arc.ref<!A, local>
  } do {
  ^bb0(%b: !arc.ref<!A, local>):
    %t = arc.ref.alloc : !arc.ref<!A, local>
    arc.ref.copy %t, %b : !arc.ref<!A, local>, !arc.ref<!A, local>
    scf.yield %t : !arc.ref<!A, local>
  }
  %1 = arc.ref.load %0 : !arc.ref<!A, local>
  return %1 : !A
}

// Merges inside `arc.execute` get slots in the body, since the op is isolated
// from above.
// CHECK-LABEL: func.func @Execute
// CHECK-NEXT:   arc.execute
// CHECK-NEXT:   ^bb0([[A:%.+]]: !arc.ref<!hw.array<2xi8>, local>, [[C:%.+]]: i1):
// CHECK-NEXT:     [[SLOT:%.+]] = arc.ref.alloc
// CHECK:          arc.ref.copy [[SLOT]], [[A]]
// CHECK:          arc.ref.copy [[SLOT]], [[A]]
// CHECK:          arc.ref.load
// CHECK-NEXT:     arc.ref.dealloc [[SLOT]]
// CHECK-NEXT:     arc.output
func.func @Execute(%arg0: !arc.ref<!A, local>, %arg1: i1) -> i8 {
  %0 = arc.execute (%arg0, %arg1 : !arc.ref<!A, local>, i1) -> (i8) {
  ^bb0(%a: !arc.ref<!A, local>, %c: i1):
    cf.cond_br %c, ^bb1(%a : !arc.ref<!A, local>), ^bb1(%a : !arc.ref<!A, local>)
  ^bb1(%b: !arc.ref<!A, local>):
    %c0 = arith.constant 0 : index
    %e = arc.ref.array_element %b[%c0] : !arc.ref<!A, local>
    %v = arc.ref.load %e : !arc.ref<i8, local>
    arc.output %v : i8
  }
  return %0 : i8
}

// A buffer passed into `arc.execute` lives until after the op.
// CHECK-LABEL: func.func @ExecuteOperand
// CHECK-NEXT:   [[BUF:%.+]] = arc.ref.alloc
// CHECK-NEXT:   arc.execute ([[BUF]]
// CHECK:        }
// CHECK-NEXT:   arc.ref.dealloc [[BUF]]
// CHECK-NEXT:   return
func.func @ExecuteOperand(%arg0: i8) {
  %0 = arc.ref.alloc : !arc.ref<!A, local>
  arc.execute (%0, %arg0 : !arc.ref<!A, local>, i8) {
  ^bb0(%a: !arc.ref<!A, local>, %x: i8):
    %c0 = arith.constant 0 : index
    %e = arc.ref.array_element %a[%c0] : !arc.ref<!A, local>
    arc.ref.store %x, %e : !arc.ref<i8, local>
    arc.output
  }
  return
}

arc.ref.global @K : !A = [1 : i8, 2 : i8]

// Aggregate values are `readonly` borrows. Merges of them get a `local` slot,
// which is forwarded as a `readonly` cast. Borrowed constants are copied into
// the slot as well.
// CHECK-LABEL: func.func @ReadonlyMerge
// CHECK-NEXT:   [[SLOT:%.+]] = arc.ref.alloc : !arc.ref<!hw.array<2xi8>, local>
// CHECK-NEXT:   [[SLOTV:%.+]] = arc.ref.kind_cast [[SLOT]] : !arc.ref<!hw.array<2xi8>, local> to !arc.ref<!hw.array<2xi8>, readonly>
// CHECK-NEXT:   [[R:%.+]] = scf.if
// CHECK-NEXT:     [[B:%.+]] = arc.ref.alloc
// CHECK:          [[BV:%.+]] = arc.ref.kind_cast [[B]]
// CHECK-NEXT:     arc.ref.copy [[SLOT]], [[BV]]
// CHECK-NEXT:     arc.ref.dealloc [[B]]
// CHECK-NEXT:     scf.yield [[SLOTV]]
// CHECK-NEXT:   } else {
// CHECK-NEXT:     [[G:%.+]] = arc.ref.get_global @K
// CHECK-NEXT:     arc.ref.copy [[SLOT]], [[G]]
// CHECK-NEXT:     scf.yield [[SLOTV]]
// CHECK-NEXT:   }
// CHECK:        arc.ref.load
// CHECK-NEXT:   arc.ref.dealloc [[SLOT]]
// CHECK-NEXT:   return
func.func @ReadonlyMerge(%c: i1, %x: i8) -> i8 {
  %0 = scf.if %c -> !arc.ref<!A, readonly> {
    %b = arc.ref.alloc : !arc.ref<!A, local>
    %c0 = arith.constant 0 : index
    %e = arc.ref.array_element %b[%c0] : !arc.ref<!A, local>
    arc.ref.store %x, %e : !arc.ref<i8, local>
    %v = arc.ref.kind_cast %b : !arc.ref<!A, local> to !arc.ref<!A, readonly>
    scf.yield %v : !arc.ref<!A, readonly>
  } else {
    %g = arc.ref.get_global @K : !arc.ref<!A, readonly>
    scf.yield %g : !arc.ref<!A, readonly>
  }
  %c1 = arith.constant 1 : index
  %e = arc.ref.array_element %0[%c1] : !arc.ref<!A, readonly>
  %r = arc.ref.load %e : !arc.ref<i8, readonly>
  return %r : i8
}

// A select borrows its operands without a copy. The buffer lives until the
// last use of the selected value; the constant needs no deallocation.
// CHECK-LABEL: func.func @ReadonlySelect
// CHECK-NEXT:   [[B:%.+]] = arc.ref.alloc
// CHECK-NOT:    arc.ref.alloc
// CHECK:        arith.select
// CHECK:        arc.ref.load
// CHECK-NEXT:   arc.ref.dealloc [[B]]
// CHECK-NEXT:   return
func.func @ReadonlySelect(%c: i1, %x: i8) -> i8 {
  %b = arc.ref.alloc : !arc.ref<!A, local>
  %c0 = arith.constant 0 : index
  %e0 = arc.ref.array_element %b[%c0] : !arc.ref<!A, local>
  arc.ref.store %x, %e0 : !arc.ref<i8, local>
  %bv = arc.ref.kind_cast %b : !arc.ref<!A, local> to !arc.ref<!A, readonly>
  %g = arc.ref.get_global @K : !arc.ref<!A, readonly>
  %s = arith.select %c, %bv, %g : !arc.ref<!A, readonly>
  %c1 = arith.constant 1 : index
  %e = arc.ref.array_element %s[%c1] : !arc.ref<!A, readonly>
  %r = arc.ref.load %e : !arc.ref<i8, readonly>
  return %r : i8
}

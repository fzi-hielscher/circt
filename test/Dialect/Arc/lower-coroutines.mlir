// RUN: circt-opt %s --arc-lower-coroutines | FileCheck %s

// The state is a variant whose first alternative marks a return, followed by
// one alternative per resume block. A valueless state enters the coroutine at
// its entry block and marks a halt.

// Empty coroutine with an immediate return. No resume blocks, so the state
// only has the return alternative and the dispatch is an unconditional branch.
// CHECK-LABEL: func.func private @Empty
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>>) -> !sim.variant<ret: !hw.struct<>>
arc.coroutine.define @Empty() {
  // CHECK: cf.br ^[[BB:.+]]
  // CHECK: ^[[BB]]:
  // CHECK: [[EMPTY:%.+]] = hw.struct_create () : !hw.struct<>
  // CHECK: [[STATE:%.+]] = sim.variant_create "ret", [[EMPTY]] : !sim.variant<ret: !hw.struct<>>
  // CHECK: return [[STATE]] : !sim.variant<ret: !hw.struct<>>
  arc.coroutine.return
}

// CHECK-LABEL: func.func private @HaltOnly
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>>, %arg1: i42) -> !sim.variant<ret: !hw.struct<>>
arc.coroutine.define @HaltOnly(%arg0: i42) {
  // CHECK: [[STATE:%.+]] = sim.valueless_variant : !sim.variant<ret: !hw.struct<>>
  // CHECK: return [[STATE]] : !sim.variant<ret: !hw.struct<>>
  arc.coroutine.halt
}

// CHECK-LABEL: func.func private @ReturnOnly
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>>, %arg1: i42) -> (!sim.variant<ret: !hw.struct<>>, i42)
arc.coroutine.define @ReturnOnly(%arg0: i42) -> i42 {
  // CHECK: cf.br ^[[BB:.+]](%arg1 : i42)
  // CHECK: ^[[BB]]([[ARG:%.+]]: i42):
  // CHECK: [[STATE:%.+]] = sim.variant_create "ret"
  // CHECK: return [[STATE]], [[ARG]] : !sim.variant<ret: !hw.struct<>>, i42
  arc.coroutine.return %arg0 : i42
}

// A single yield whose resume block persists no values. The resume block still
// gets its own, empty alternative, which identifies where to resume.
// CHECK-LABEL: func.func private @YieldStateless
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<>>, %arg1: i42) -> (!sim.variant<ret: !hw.struct<>, r1: !hw.struct<>>, i42)
arc.coroutine.define @YieldStateless(%arg0: i42) -> i42 {
  // CHECK: [[IS_R1:%.+]] = sim.variant_contains "r1", %arg0
  // CHECK: cf.cond_br [[IS_R1]], ^[[TRAMPOLINE:.+]], ^[[ENTRY:.+]](%arg1 : i42)
  // CHECK: ^[[ENTRY]]([[ARG:%.+]]: i42):
  // CHECK: [[EMPTY:%.+]] = hw.struct_create () : !hw.struct<>
  // CHECK: [[STATE:%.+]] = sim.variant_create "r1", [[EMPTY]]
  // CHECK: return [[STATE]], [[ARG]]
  arc.coroutine.yield (%arg0 : i42), ^bb1
  // CHECK: ^[[TRAMPOLINE]]:
  // CHECK: cf.br ^[[RESUME:.+]](%arg1 : i42)
  // CHECK: ^[[RESUME]]([[FRESH:%.+]]: i42):
  // CHECK: sim.variant_create "ret"
  // CHECK: return {{%.+}}, [[FRESH]]
^bb1(%arg1: i42):
  arc.coroutine.return %arg1 : i42
}

// A yield with an explicit destination operand; the value is persisted in the
// resume block's variant alternative.
// CHECK-LABEL: func.func private @YieldPersist
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i42>>, %arg1: i42)
// CHECK-SAME: -> (!sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i42>>, i42)
arc.coroutine.define @YieldPersist(%arg0: i42) -> i42 {
  // CHECK: [[IS_R1:%.+]] = sim.variant_contains "r1", %arg0
  // CHECK: cf.cond_br [[IS_R1]], ^[[TRAMPOLINE:.+]], ^[[ENTRY:.+]](%arg1 : i42)
  // CHECK: ^[[ENTRY]]([[ARG:%.+]]: i42):
  // CHECK: [[VARIANT:%.+]] = hw.struct_create ([[ARG]]) : !hw.struct<f0: i42>
  // CHECK: [[STATE:%.+]] = sim.variant_create "r1", [[VARIANT]]
  // CHECK: return [[STATE]], [[ARG]]
  arc.coroutine.yield (%arg0 : i42), ^bb1(%arg0 : i42)
  // CHECK: ^[[TRAMPOLINE]]:
  // CHECK: [[VARIANT2:%.+]] = sim.variant_extract %arg0["r1"]
  // CHECK: [[FIELD:%.+]] = hw.struct_explode [[VARIANT2]]
  // CHECK: cf.br ^[[RESUME:.+]](%arg1, [[FIELD]] : i42, i42)
  // CHECK: ^[[RESUME]]([[FRESH:%.+]]: i42, [[OLD:%.+]]: i42):
  // CHECK: [[SUM:%.+]] = comb.add [[FRESH]], [[OLD]]
  // CHECK: return {{%.+}}, [[SUM]]
^bb1(%fresh: i42, %old: i42):
  %sum = comb.add %fresh, %old : i42
  arc.coroutine.return %sum : i42
}

// Each resume block is checked in turn. A valueless state falls through to the
// entry block.
// CHECK-LABEL: func.func private @TwoResumes
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>, r2: !hw.struct<>>, %arg1: i8)
arc.coroutine.define @TwoResumes(%arg0: i8) -> i8 {
  // CHECK: [[IS_R1:%.+]] = sim.variant_contains "r1", %arg0
  // CHECK: cf.cond_br [[IS_R1]], ^[[T1:.+]], ^[[CHECK2:.+]]{{$}}
  // CHECK: ^[[CHECK2]]:
  // CHECK: [[IS_R2:%.+]] = sim.variant_contains "r2", %arg0
  // CHECK: cf.cond_br [[IS_R2]], ^[[T2:.+]], ^{{.+}}(%arg1 : i8)
  // CHECK: ^[[T1]]:
  // CHECK: sim.variant_extract %arg0["r1"]
  // CHECK: sim.variant_create "r2"
  // CHECK: ^[[T2]]:
  // CHECK: sim.variant_extract %arg0["r2"]
  // CHECK: sim.variant_create "ret"
  arc.coroutine.yield (%arg0 : i8), ^first(%arg0 : i8)
^first(%a: i8, %x: i8):
  arc.coroutine.yield (%a : i8), ^second
^second(%b: i8):
  arc.coroutine.return %b : i8
}

// A value that is live across a yield without being a destination operand. It
// must be captured as a trailing block argument of the resume block and
// persisted.
// CHECK-LABEL: func.func private @LiveAcrossYield
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i42>>, %arg1: i42)
arc.coroutine.define @LiveAcrossYield(%arg0: i42) -> i42 {
  // CHECK: ^[[ENTRY:.+]]([[ARG:%.+]]: i42):
  // CHECK: [[MUL:%.+]] = comb.mul [[ARG]], [[ARG]]
  // CHECK: [[VARIANT:%.+]] = hw.struct_create ([[MUL]]) : !hw.struct<f0: i42>
  // CHECK: sim.variant_create "r1", [[VARIANT]]
  %0 = comb.mul %arg0, %arg0 : i42
  arc.coroutine.yield (%arg0 : i42), ^bb1
  // CHECK: [[VARIANT2:%.+]] = sim.variant_extract %arg0["r1"]
  // CHECK: [[FIELD:%.+]] = hw.struct_explode [[VARIANT2]]
  // CHECK: cf.br ^[[RESUME:.+]](%arg1, [[FIELD]] : i42, i42)
  // CHECK: ^[[RESUME]]([[FRESH:%.+]]: i42, [[OLD:%.+]]: i42):
  // CHECK: comb.add [[OLD]], [[FRESH]]
^bb1(%fresh: i42):
  %1 = comb.add %0, %fresh : i42
  arc.coroutine.return %1 : i42
}

// A constant that is live across a yield is rematerialized in the resume
// block instead of being persisted.
// CHECK-LABEL: func.func private @ConstAcrossYield
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<>>) -> (!sim.variant<ret: !hw.struct<>, r1: !hw.struct<>>, i42)
arc.coroutine.define @ConstAcrossYield() -> i42 {
  // CHECK: [[CONST:%.+]] = hw.constant 9001 : i42
  // CHECK: return {{%.+}}, [[CONST]]
  %0 = hw.constant 9001 : i42
  arc.coroutine.yield (%0 : i42), ^bb1
  // CHECK: [[CONST2:%.+]] = hw.constant 9001 : i42
  // CHECK: return {{%.+}}, [[CONST2]]
^bb1:
  arc.coroutine.return %0 : i42
}

// As above, but for the quasi constant inferred context.
// CHECK-LABEL: func.func private @InferredContextAcrossYield
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<>>) -> (!sim.variant<ret: !hw.struct<>, r1: !hw.struct<>>, !arc.context)
arc.coroutine.define @InferredContextAcrossYield() -> !arc.context {
  // CHECK: [[CTXT:%.+]] = arc.inferred_context
  // CHECK: return {{%.+}}, [[CTXT]]
  %0 = arc.inferred_context
  arc.coroutine.yield (%0 : !arc.context), ^bb1
  // CHECK: [[CTXT2:%.+]] = arc.inferred_context
  // CHECK: return {{%.+}}, [[CTXT2]]
^bb1:
  arc.coroutine.return %0 : !arc.context
}

// A value used across an ordinary branch without crossing a suspension point
// is not captured; the using block keeps referring to the dominating
// definition instead of receiving a block argument.
// CHECK-LABEL: func.func private @DominatedUseAcrossBranch
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<>>, %arg1: i42)
arc.coroutine.define @DominatedUseAcrossBranch(%arg0: i42) -> i42 {
  // CHECK: ^{{.+}}([[ARG:%.+]]: i42):
  // CHECK: [[MUL:%.+]] = comb.mul [[ARG]], [[ARG]]
  // CHECK-NEXT: cf.br ^[[BB:.+]]{{$}}
  %0 = comb.mul %arg0, %arg0 : i42
  cf.br ^bb1
  // CHECK: ^[[BB]]:
  // CHECK: comb.add [[MUL]], [[ARG]]
^bb1:
  %1 = comb.add %0, %arg0 : i42
  arc.coroutine.yield (%1 : i42), ^bb2
^bb2(%fresh: i42):
  arc.coroutine.return %fresh : i42
}

// A value live across a yield is captured as a trailing block argument of the
// resume block only. Blocks downstream of the resume block use the captured
// value through dominance and receive no arguments of their own.
// CHECK-LABEL: func.func private @CaptureOnlyAtResume
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i42>>, %arg1: i42)
arc.coroutine.define @CaptureOnlyAtResume(%arg0: i42) -> i42 {
  // CHECK: ^{{.+}}([[ARG:%.+]]: i42):
  // CHECK: [[MUL:%.+]] = comb.mul [[ARG]], [[ARG]]
  // CHECK: hw.struct_create ([[MUL]])
  %0 = comb.mul %arg0, %arg0 : i42
  arc.coroutine.yield (%arg0 : i42), ^bb1
  // CHECK: ^[[RESUME:.+]]([[FRESH:%.+]]: i42, [[OLD:%.+]]: i42):
  // CHECK-NEXT: cf.br ^[[TAIL:.+]]{{$}}
^bb1(%fresh: i42):
  cf.br ^bb2
  // CHECK: ^[[TAIL]]:
  // CHECK: [[ADD:%.+]] = comb.add [[OLD]], [[FRESH]]
  // CHECK: return {{%.+}}, [[ADD]]
^bb2:
  %1 = comb.add %0, %fresh : i42
  arc.coroutine.return %1 : i42
}

// Where a path through a resume block rejoins a path carrying the original
// definition, the join block receives a merging block argument. Only the
// resume block and the join block are touched.
// CHECK-LABEL: func.func private @RejoinAfterResume
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i42>>, %arg1: i1, %arg2: i42)
arc.coroutine.define @RejoinAfterResume(%arg0: i1, %arg1: i42) -> i42 {
  // CHECK: ^{{.+}}([[COND:%.+]]: i1, [[INIT:%.+]]: i42):
  // CHECK: [[MUL:%.+]] = comb.mul [[INIT]], [[INIT]]
  // CHECK: cf.cond_br [[COND]], ^[[SUSPEND:.+]], ^[[JOIN:.+]]([[MUL]] : i42)
  %0 = comb.mul %arg1, %arg1 : i42
  cf.cond_br %arg0, ^suspend, ^join
  // CHECK: ^[[SUSPEND]]:
  // CHECK: hw.struct_create ([[MUL]])
^suspend:
  arc.coroutine.yield (%arg1 : i42), ^resume
  // CHECK: ^{{.+}}({{%.+}}: i1, {{%.+}}: i42, [[OLD:%.+]]: i42):
  // CHECK-NEXT: cf.br ^[[JOIN]]([[OLD]] : i42)
^resume(%f0: i1, %f1: i42):
  cf.br ^join
  // CHECK: ^[[JOIN]]([[MERGED:%.+]]: i42):
  // CHECK: return {{%.+}}, [[MERGED]]
^join:
  arc.coroutine.return %0 : i42
}

// A merge block whose predecessors all carry the original definition does not
// receive a block argument; only the resume block captures the value.
// CHECK-LABEL: func.func private @MergeBeforeYield
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i42>>, %arg1: i1, %arg2: i42)
arc.coroutine.define @MergeBeforeYield(%arg0: i1, %arg1: i42) -> i42 {
  // CHECK: ^{{.+}}([[COND:%.+]]: i1, [[INIT:%.+]]: i42):
  // CHECK: [[MUL:%.+]] = comb.mul [[INIT]], [[INIT]]
  // CHECK: cf.cond_br [[COND]], ^[[A:.+]], ^[[B:.+]]{{$}}
  %0 = comb.mul %arg1, %arg1 : i42
  cf.cond_br %arg0, ^a, ^b
  // CHECK: ^[[A]]:
  // CHECK-NEXT: cf.br ^[[MERGE:.+]]{{$}}
^a:
  cf.br ^merge
  // CHECK: ^[[B]]:
  // CHECK-NEXT: cf.br ^[[MERGE]]{{$}}
^b:
  cf.br ^merge
  // CHECK: ^[[MERGE]]:
  // CHECK: hw.struct_create ([[MUL]])
^merge:
  arc.coroutine.yield (%arg1 : i42), ^resume
  // CHECK: ^{{.+}}({{%.+}}: i1, {{%.+}}: i42, [[OLD:%.+]]: i42):
  // CHECK: return {{%.+}}, [[OLD]]
^resume(%f0: i1, %f1: i42):
  arc.coroutine.return %0 : i42
}

// All three terminators in one coroutine.
// CHECK-LABEL: func.func private @AllTerminators
arc.coroutine.define @AllTerminators(%arg0: i1) -> i8 {
  %c0 = hw.constant 0 : i8
  cf.cond_br %arg0, ^suspend, ^stop
  // CHECK: sim.variant_create "r1"
  // CHECK: return
^suspend:
  arc.coroutine.yield (%c0 : i8), ^resume
  // CHECK: sim.variant_create "ret"
  // CHECK: return
^resume(%fresh: i1):
  %c1 = hw.constant 1 : i8
  arc.coroutine.return %c1 : i8
  // CHECK: sim.valueless_variant
  // CHECK: return
^stop:
  arc.coroutine.halt %c0 : i8
}

// Two yields targeting the same resume block share the same variant
// alternative.
// CHECK-LABEL: func.func private @SharedResume
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i32>>, %arg1: i1)
arc.coroutine.define @SharedResume(%arg0: i1) -> i32 {
  // CHECK: sim.variant_contains "r1", %arg0
  // CHECK-NOT: sim.variant_contains
  %c0 = hw.constant 0 : i32
  %c1 = hw.constant 1 : i32
  cf.cond_br %arg0, ^a, ^b
  // CHECK: sim.variant_create "r1"
  // CHECK: return
^a:
  arc.coroutine.yield (%c0 : i32), ^resume(%c0 : i32)
  // CHECK: sim.variant_create "r1"
  // CHECK: return
^b:
  arc.coroutine.yield (%c1 : i32), ^resume(%c1 : i32)
  // CHECK: sim.variant_extract %arg0["r1"]
  // CHECK: hw.struct_explode
^resume(%fresh: i1, %old: i32):
  arc.coroutine.return %old : i32
}

// Child coroutine used by the nesting tests below.
// CHECK-LABEL: func.func private @Child
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>)
// CHECK-SAME: -> (!sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>, i8)
arc.coroutine.define @Child() -> i8 {
  %c1 = hw.constant 1 : i8
  arc.coroutine.yield (%c1 : i8), ^bb1(%c1 : i8)
^bb1(%old: i8):
  arc.coroutine.return %old : i8
}

// A nested coroutine call. The call lowers to a regular function call, the
// start state to a valueless variant, and the return check to a variant query.
// CHECK-LABEL: func.func private @NestedCall
arc.coroutine.define @NestedCall() -> i1 {
  // CHECK: [[STATE:%.+]] = sim.valueless_variant : !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>
  // CHECK: [[CALL:%.+]]:2 = call @Child([[STATE]])
  // CHECK-SAME: (!sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>) -> (!sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>, i8)
  // CHECK: [[DONE:%.+]] = sim.variant_contains "ret", [[CALL]]#0
  // CHECK: return {{%.+}}, [[DONE]]
  %state = arc.coroutine.start_state : !arc.coroutine_state<@Child>
  %s, %r = arc.coroutine.call @Child(%state) : (!arc.coroutine_state<@Child>) -> (!arc.coroutine_state<@Child>, i8)
  %done = arc.coroutine.is_return %s : !arc.coroutine_state<@Child>
  arc.coroutine.return %done : i1
}

// A nested coroutine call carried across a yield. The child's state is
// embedded in the parent's persisted state variant.
// CHECK-LABEL: func.func private @NestedCarried
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>>>)
arc.coroutine.define @NestedCarried() -> i8 {
  %state = arc.coroutine.start_state : !arc.coroutine_state<@Child>
  cf.br ^loop(%state : !arc.coroutine_state<@Child>)
  // CHECK: [[CALL:%.+]]:2 = call @Child
  // CHECK: sim.variant_is_valueless [[CALL]]#0
^loop(%s: !arc.coroutine_state<@Child>):
  %s2, %r = arc.coroutine.call @Child(%s) : (!arc.coroutine_state<@Child>) -> (!arc.coroutine_state<@Child>, i8)
  %halted = arc.coroutine.is_halt %s2 : !arc.coroutine_state<@Child>
  cf.cond_br %halted, ^done, ^suspend
  // CHECK: [[VARIANT:%.+]] = hw.struct_create ([[CALL]]#0) : !hw.struct<f0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>>
  // CHECK: sim.variant_create "r1", [[VARIANT]]
  // CHECK: return
^suspend:
  arc.coroutine.yield (%r : i8), ^resume(%s2 : !arc.coroutine_state<@Child>)
  // CHECK: [[VARIANT2:%.+]] = sim.variant_extract %arg0["r1"]
  // CHECK: hw.struct_explode [[VARIANT2]]
^resume(%s3: !arc.coroutine_state<@Child>):
  cf.br ^loop(%s3 : !arc.coroutine_state<@Child>)
^done:
  arc.coroutine.return %r : i8
}

// A non-coroutine driver function polling a coroutine in a loop. The state
// flows through loop-carried block arguments, which must be retyped.
// CHECK-LABEL: func.func private @Driver
func.func private @Driver() -> i8 {
  // CHECK: [[STATE:%.+]] = sim.valueless_variant : !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>
  // CHECK: cf.br ^[[LOOP:.+]]([[STATE]] : !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>)
  %state = arc.coroutine.start_state : !arc.coroutine_state<@Child>
  cf.br ^loop(%state : !arc.coroutine_state<@Child>)
  // CHECK: ^[[LOOP]]([[S:%.+]]: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>):
  // CHECK: [[CALL:%.+]]:2 = call @Child([[S]])
  // CHECK: [[DONE:%.+]] = sim.variant_contains "ret", [[CALL]]#0
  // CHECK: cf.cond_br [[DONE]], ^[[EXIT:.+]], ^[[LOOP]]([[CALL]]#0 : !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>)
^loop(%s: !arc.coroutine_state<@Child>):
  %s2, %r = arc.coroutine.call @Child(%s) : (!arc.coroutine_state<@Child>) -> (!arc.coroutine_state<@Child>, i8)
  %done = arc.coroutine.is_return %s2 : !arc.coroutine_state<@Child>
  cf.cond_br %done, ^exit, ^loop(%s2 : !arc.coroutine_state<@Child>)
  // CHECK: ^[[EXIT]]:
  // CHECK: return [[CALL]]#1 : i8
^exit:
  return %r : i8
}

// Unrelated ops referring to the opaque types directly. The function
// signatures and call types must be concretized.
// CHECK-LABEL: func.func private @Helper(!sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>) -> i1
func.func private @Helper(!arc.coroutine_state<@Child>) -> i1

// CHECK-LABEL: func.func private @CallsHelper
// CHECK-SAME: (%arg0: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>) -> i1
func.func private @CallsHelper(%arg0: !arc.coroutine_state<@Child>) -> i1 {
  // CHECK: [[RESULT:%.+]] = call @Helper(%arg0) : (!sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>) -> i1
  // CHECK: return [[RESULT]] : i1
  %0 = func.call @Helper(%arg0) : (!arc.coroutine_state<@Child>) -> i1
  return %0 : i1
}

// Opaque types nested within aggregate types on unrelated ops.
// CHECK-LABEL: func.func private @AggregateHelper
// CHECK-SAME: (!hw.struct<s: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>, p: i1>)
// CHECK-SAME: -> !hw.array<2xstruct<x: !sim.variant<ret: !hw.struct<>, r1: !hw.struct<f0: i8>>>>
func.func private @AggregateHelper(!hw.struct<s: !arc.coroutine_state<@Child>, p: i1>) -> !hw.array<2xstruct<x: !arc.coroutine_state<@Child>>>

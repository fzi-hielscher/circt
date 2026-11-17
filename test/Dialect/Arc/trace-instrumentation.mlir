// RUN: circt-opt %s -arc-insert-runtime -arc-infer-context -arc-lower-layout -lower-arc-to-llvm -canonicalize | FileCheck %s

func.func @bar(%s: !arc.context, %v: i130) {
  %s1_state = arc.context.state %s : !arc.ref<!hw.struct<s: i130>, state>
  %s1 = arc.ref.field %s1_state["s"] : !arc.ref<!hw.struct<s: i130>, state>
  arc.ref.store %v, %s1 tap @foo[1] : !arc.ref<i130, state>
  return
}

arc.model @foo io !hw.modty<> storageBytes 17 traceTaps [#arc.trace_tap<i32, 0, ["sig32"]>, #arc.trace_tap<i130, 4, ["sig130"]>] {
  ^bb0(%arg0: !arc.context):
  %cst_i32 = hw.constant 123 : i32
  %cst_i130 = hw.constant -1 : i130
  %s0_state = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i32>, state>
  %s0 = arc.ref.field %s0_state["s"] : !arc.ref<!hw.struct<s: i32>, state>
  func.call @bar(%arg0, %cst_i130): (!arc.context, i130) -> ()
  arc.ref.store %cst_i32, %s0 tap @foo[0] : !arc.ref<i32, state>
}

// CHECK-DAG: llvm.func private @_arc_trace_instrument_i192(%arg0: !llvm.ptr, %arg1: i64, %arg2: i192)
// CHECK-DAG: llvm.func private @_arc_trace_instrument_i64(%arg0: !llvm.ptr, %arg1: i64, %arg2: i64)

// CHECK-LABEL: llvm.func @bar(%arg0: !llvm.ptr, %arg1: i130)
// CHECK-NOT:   llvm.store
// CHECK:       %[[OLDVAL:.+]] = llvm.load %[[STATE:.+]] : !llvm.ptr -> i130
// CHECK-NEXT:  %[[CMP:.+]] = llvm.icmp "ne" %arg1, %[[OLDVAL]] : i130
// CHECK-NEXT:  llvm.cond_br %[[CMP]], ^[[BB1:.+]], ^[[BB2:.+]]
// CHECK-NEXT:  ^[[BB1]]:
// CHECK-DAG:   llvm.store %arg1, %[[STATE]] : i130, !llvm.ptr
// CHECK-DAG:   llvm.call @_arc_trace_instrument_i192
// CHECK:       ^[[BB2]]:

// CHECK-LABEL: llvm.func @foo_eval(%arg0: !llvm.ptr)
// CHECK-NOT:   llvm.store
// CHECK:       %[[CONST123:.+]] = {{.+}}(123 : i32)
// CHECK-NOT:   llvm.store
// CHECK:       %[[OLDVAL:.+]] = llvm.load %[[STATE:.+]] : !llvm.ptr -> i32
// CHECK-NEXT:  %[[CMP:.+]] = llvm.icmp "ne" %{{.+}}, %[[OLDVAL]] : i32
// CHECK-NEXT:  llvm.cond_br %[[CMP]], ^[[BB1:.+]], ^[[BB2:.+]]
// CHECK-NEXT:  ^[[BB1]]:
// CHECK-DAG:   llvm.store %[[CONST123]], %[[STATE]] : i32, !llvm.ptr
// CHECK-DAG:   llvm.call @_arc_trace_instrument_i64
// CHECK:       ^[[BB2]]:

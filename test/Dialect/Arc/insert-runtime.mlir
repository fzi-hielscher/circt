// RUN: circt-opt %s --arc-insert-runtime --split-input-file | FileCheck %s --check-prefixes=CHECK,NOARGS
// RUN: circt-opt %s --arc-insert-runtime="trace-file=C:\tcf.abc extra-args='debug;bar'" --split-input-file | FileCheck %s --check-prefixes=CHECK,RTARGS

// CHECK-DAG: llvm.func @arcRuntimeIR_allocInstance(!llvm.ptr, !llvm.ptr) -> (!llvm.ptr {llvm.align = 16 : i64, llvm.noalias, llvm.nonnull, llvm.noundef})
// CHECK-DAG: llvm.func @arcRuntimeIR_deleteInstance(!llvm.ptr)
// CHECK-DAG: llvm.func @arcRuntimeIR_onEval(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree})
// CHECK-DAG: arc.runtime.model @arcRuntimeModel_counter "counter" numStateBytes 4

arc.runtime.model @noTouchy "dontTouch" numStateBytes 4

arc.model @counter io !hw.modty<input clk : i1, output o : i8> storageBytes 4 {
^bb0(%arg0: !arc.context):
    %c1_i8 = hw.constant 1 : i8
    %in_clk = arc.root_input "clk" {offset = 0 : i32} : !arc.ref<i1, state>
    %0 = arc.alloc_state {offset = 1 : i32} : !arc.ref<i8, state>
    %1 = arc.alloc_state {offset = 2 : i32} : !arc.ref<i1, state>
    %out_o = arc.root_output "o" {offset = 3 : i32} : !arc.ref<i8, state>
    %state2 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i1>, state>
    %2 = arc.ref.field %state2["s"] : !arc.ref<!hw.struct<s: i1>, state>
    %3 = arc.ref.load %2 : !arc.ref<i1, state>
    %state4 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i1>, state>
    %4 = arc.ref.field %state4["s"] : !arc.ref<!hw.struct<s: i1>, state>
    %5 = arc.ref.load %4 : !arc.ref<i1, state>
    arc.ref.store %3, %4 : !arc.ref<i1, state>
    %6 = comb.xor %5, %3 : i1
    %7 = comb.and %6, %3 : i1
    scf.if %7 {
        %state11 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i8>, state>
        %11 = arc.ref.field %state11["s"] : !arc.ref<!hw.struct<s: i8>, state>
        %12 = arc.ref.load %11 : !arc.ref<i8, state>
        %13 = comb.add %12, %c1_i8 : i8
        arc.ref.store %13, %11 : !arc.ref<i8, state>
    }
    %state8 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i8>, state>
    %8 = arc.ref.field %state8["s"] : !arc.ref<!hw.struct<s: i8>, state>
    %9 = arc.ref.load %8 : !arc.ref<i8, state>
    %state10 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i8>, state>
    %10 = arc.ref.field %state10["s"] : !arc.ref<!hw.struct<s: i8>, state>
    arc.ref.store %9, %10 : !arc.ref<i8, state>
}

func.func @main() {
  %zero = arith.constant 0 : i1
  %one = arith.constant 1 : i1
  %lb = arith.constant 0 : index
  %ub = arith.constant 10 : index
  %step = arith.constant 1 : index

  // NOARGS-LABEL: arc.sim.instantiate @counter as %arg0 runtime @arcRuntimeModel_counter()
  // RTARGS-LABEL: arc.sim.instantiate @counter as %arg0 runtime @arcRuntimeModel_counter("traceFile=\22C:\\\\tcf.abc\22;debug;bar")
  arc.sim.instantiate @counter as %model {
    // CHECK: [[RTINST:%.*]] = builtin.unrealized_conversion_cast %arg0 : !arc.sim.instance<@counter> to !llvm.ptr
    scf.for %i = %lb to %ub step %step {
      // CHECK:      arc.sim.set_input
      // CHECK-NEXT: llvm.call @arcRuntimeIR_onEval([[RTINST]])
      // CHECK-NEXT: arc.sim.step
      // CHECK-NEXT: arc.sim.set_input
      // CHECK-NEXT: llvm.call @arcRuntimeIR_onEval([[RTINST]])
      // CHECK-NEXT: arc.sim.step
      // CHECK-NOT:  arcRuntimeIR_onEval
      arc.sim.set_input %model, "clk" = %one : i1, !arc.sim.instance<@counter>
      arc.sim.step %model : !arc.sim.instance<@counter>
      arc.sim.set_input %model, "clk" = %zero : i1, !arc.sim.instance<@counter>
      arc.sim.step %model : !arc.sim.instance<@counter>
    }
  }

  // NOARGS-LABEL: arc.sim.instantiate @counter as %arg0 runtime @arcRuntimeModel_counter("workDir=\22./myWorkDir\22;traceFile=overrides.vcd")
  // RTARGS-LABEL: arc.sim.instantiate @counter as %arg0 runtime @arcRuntimeModel_counter("traceFile=\22C:\\\\tcf.abc\22;workDir=\22./myWorkDir\22;traceFile=overrides.vcd;debug;bar")
  arc.sim.instantiate @counter as %model runtime ("workDir=\22./myWorkDir\22;traceFile=overrides.vcd") {
    // CHECK: [[RTINST:%.*]] = builtin.unrealized_conversion_cast %arg0 : !arc.sim.instance<@counter> to !llvm.ptr
    // CHECK-NEXT: llvm.call @arcRuntimeIR_onEval([[RTINST]])
    // CHECK-NEXT: arc.sim.step
    // CHECK-NOT:  arcRuntimeIR_onEval
    arc.sim.step %model : !arc.sim.instance<@counter>
  }

  // CHECK-LABEL: arc.sim.instantiate @counter as %arg0 runtime @noTouchy("foo")
  // CHECK-NOT: arcRuntimeIR_onEval
  arc.sim.instantiate @counter as %model runtime @noTouchy("foo") {
    arc.sim.step %model : !arc.sim.instance<@counter>
  }
  return
}


// -----

// Model without instance

// CHECK-NOT: llvm.func @arcRuntimeIR_
// CHECK: arc.runtime.model @arcRuntimeModel_counter "counter" numStateBytes 4
// CHECK-NOT: llvm.func @arcRuntimeIR_

arc.model @counter io !hw.modty<input clk : i1, output o : i8> storageBytes 4 {
^bb0(%arg0: !arc.context):
    %c1_i8 = hw.constant 1 : i8
    %in_clk = arc.root_input "clk" {offset = 0 : i32} : !arc.ref<i1, state>
    %0 = arc.alloc_state {offset = 1 : i32} : !arc.ref<i8, state>
    %1 = arc.alloc_state {offset = 2 : i32} : !arc.ref<i1, state>
    %out_o = arc.root_output "o" {offset = 3 : i32} : !arc.ref<i8, state>
    %state2 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i1>, state>
    %2 = arc.ref.field %state2["s"] : !arc.ref<!hw.struct<s: i1>, state>
    %3 = arc.ref.load %2 : !arc.ref<i1, state>
    %state4 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i1>, state>
    %4 = arc.ref.field %state4["s"] : !arc.ref<!hw.struct<s: i1>, state>
    %5 = arc.ref.load %4 : !arc.ref<i1, state>
    arc.ref.store %3, %4 : !arc.ref<i1, state>
    %6 = comb.xor %5, %3 : i1
    %7 = comb.and %6, %3 : i1
    scf.if %7 {
        %state11 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i8>, state>
        %11 = arc.ref.field %state11["s"] : !arc.ref<!hw.struct<s: i8>, state>
        %12 = arc.ref.load %11 : !arc.ref<i8, state>
        %13 = comb.add %12, %c1_i8 : i8
        arc.ref.store %13, %11 : !arc.ref<i8, state>
    }
    %state8 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i8>, state>
    %8 = arc.ref.field %state8["s"] : !arc.ref<!hw.struct<s: i8>, state>
    %9 = arc.ref.load %8 : !arc.ref<i8, state>
    %state10 = arc.context.state %arg0 : !arc.ref<!hw.struct<s: i8>, state>
    %10 = arc.ref.field %state10["s"] : !arc.ref<!hw.struct<s: i8>, state>
    arc.ref.store %9, %10 : !arc.ref<i8, state>
}

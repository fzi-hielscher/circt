// RUN: circt-opt %s --lower-arc-to-llvm | FileCheck %s

// All runtime functions are declared, whether they are used or not.
// CHECK-DAG: llvm.func @arcRuntimeIR_allocInstance(!llvm.ptr, !llvm.ptr) -> (!llvm.ptr {llvm.align = 16 : i64, llvm.noalias, llvm.nonnull, llvm.noundef})
// CHECK-DAG: llvm.func @arcRuntimeIR_deleteInstance(!llvm.ptr)
// CHECK-DAG: llvm.func @arcRuntimeIR_initialize(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree}) -> i64
// CHECK-DAG: llvm.func @arcRuntimeIR_eval(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree}) -> i64
// CHECK-DAG: llvm.func @arcRuntimeIR_run(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree}) -> i64
// CHECK-DAG: llvm.func @arcRuntimeIR_finalize(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree}) -> i64
// CHECK-DAG: llvm.func @arcRuntimeIR_format(!llvm.ptr, ...)
// CHECK-DAG: llvm.func @arcRuntimeIR_formatToStream(!llvm.ptr, !llvm.ptr, ...)
// CHECK-DAG: llvm.func @arcRuntimeIR_getStderrStream() -> !llvm.ptr
// CHECK-DAG: llvm.func @arcRuntimeIR_swapTraceBuffer(!llvm.ptr {llvm.noalias, llvm.nocapture, llvm.nofree, llvm.readonly}) -> (!llvm.ptr {llvm.align = 8 : i64, llvm.noalias, llvm.nonnull, llvm.noundef})

// An existing declaration with a matching signature is kept as it is.
// CHECK-DAG: llvm.func @arcRuntimeIR_getStdoutStream() -> !llvm.ptr attributes {sym_visibility = "private"}
// CHECK-NOT: llvm.func @arcRuntimeIR_getStdoutStream
llvm.func @arcRuntimeIR_getStdoutStream() -> !llvm.ptr attributes {sym_visibility = "private"}

// CHECK-LABEL: llvm.func @RuntimeCalls
// CHECK-SAME:    ([[MODEL:%.+]]: !llvm.ptr, [[ARGS:%.+]]: !llvm.ptr, [[FMT:%.+]]: !llvm.ptr, [[X:%.+]]: i32)
func.func @RuntimeCalls(%model: !llvm.ptr, %args: !llvm.ptr, %fmt: !llvm.ptr, %x: i32) {
  // CHECK-NEXT: [[CTX:%.+]] = llvm.call @arcRuntimeIR_allocInstance([[MODEL]], [[ARGS]]) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  %ctx = arc.runtime_call.alloc_instance %model, %args : (!llvm.ptr, !llvm.ptr) -> !arc.context
  // CHECK-NEXT: llvm.call @arcRuntimeIR_initialize([[CTX]]) : (!llvm.ptr) -> i64
  %0 = arc.runtime_call.initialize %ctx : (!arc.context) -> i64
  // CHECK-NEXT: llvm.call @arcRuntimeIR_eval([[CTX]]) : (!llvm.ptr) -> i64
  %1 = arc.runtime_call.eval %ctx : (!arc.context) -> i64
  // CHECK-NEXT: llvm.call @arcRuntimeIR_run([[CTX]]) : (!llvm.ptr) -> i64
  %2 = arc.runtime_call.run %ctx : (!arc.context) -> i64
  // CHECK-NEXT: llvm.call @arcRuntimeIR_swapTraceBuffer([[CTX]]) : (!llvm.ptr) -> !llvm.ptr
  %3 = arc.runtime_call.swap_trace_buffer %ctx : (!arc.context) -> !llvm.ptr
  // CHECK-NEXT: [[STDOUT:%.+]] = llvm.call @arcRuntimeIR_getStdoutStream() : () -> !llvm.ptr
  %stdout = arc.runtime_call.get_stdout_stream : () -> !llvm.ptr
  // CHECK-NEXT: llvm.call @arcRuntimeIR_getStderrStream() : () -> !llvm.ptr
  %stderr = arc.runtime_call.get_stderr_stream : () -> !llvm.ptr
  // CHECK-NEXT: llvm.call @arcRuntimeIR_format([[FMT]]) vararg(!llvm.func<void (ptr, ...)>) : (!llvm.ptr) -> ()
  arc.runtime_call.format %fmt : (!llvm.ptr) -> ()
  // CHECK-NEXT: llvm.call @arcRuntimeIR_formatToStream([[STDOUT]], [[FMT]], [[X]]) vararg(!llvm.func<void (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, i32) -> ()
  arc.runtime_call.format_to_stream %stdout, %fmt, %x : (!llvm.ptr, !llvm.ptr, i32) -> ()
  // CHECK-NEXT: llvm.call @arcRuntimeIR_finalize([[CTX]]) : (!llvm.ptr) -> i64
  %4 = arc.runtime_call.finalize %ctx : (!arc.context) -> i64
  // CHECK-NEXT: llvm.call @arcRuntimeIR_deleteInstance([[CTX]]) : (!llvm.ptr) -> ()
  arc.runtime_call.delete_instance %ctx : (!arc.context) -> ()
  return
}

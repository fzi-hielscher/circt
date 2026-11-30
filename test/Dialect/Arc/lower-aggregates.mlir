// RUN: circt-opt %s --arc-lower-aggregates -o - | FileCheck %s

// Constants are hoisted into deduplicated globals.
// CHECK-DAG: arc.ref.global @[[CONST:.+]] : !hw.array<2xi32> = [0 : i32, 1 : i32]
// CHECK-DAG: arc.ref.global @[[SCONST:.+]] : !hw.struct<a: i1, b: !hw.array<2xi8>> = [true, [1 : i8, 2 : i8]]
// CHECK-NOT: arc.ref.global

// CHECK-LABEL: @test_func_arg
// CHECK-SAME: %arg0: !arc.ref<!hw.array<2xi32>, readonly>
func.func @test_func_arg(%a: !hw.array<2xi32>, %b: i32) -> i32 {
  return %b : i32
}

// Array results are returned through a leading sret argument.
// CHECK-LABEL: @test_func_result
// CHECK-SAME: (%arg0: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %arg1: !arc.ref<!hw.array<2xi32>, readonly>) {
// CHECK-NEXT: arc.ref.copy %arg0, %arg1
// CHECK-NEXT: return{{$}}
func.func @test_func_result(%a: !hw.array<2xi32>) -> !hw.array<2xi32> {
  return %a : !hw.array<2xi32>
}

// The caller allocates a buffer for the callee to return the array in, and
// uses that buffer in place of the call's result.
// CHECK-LABEL: func.func @test_func_call
// CHECK-SAME: (%[[ARG0:.*]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[ARG1:.*]]: !arc.ref<!hw.array<2xi32>, readonly>) {
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: call @test_func_result(%[[BUF]], %[[ARG1]]) : (!arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, readonly>) -> ()
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[ARG0]], %[[BUFV]]
// CHECK-NEXT: return{{$}}
func.func @test_func_call(%a: !hw.array<2xi32>) -> !hw.array<2xi32> {
  %0 = func.call @test_func_result(%a) : (!hw.array<2xi32>) -> !hw.array<2xi32>
  return %0 : !hw.array<2xi32>
}

// The sret buffers are matched with the array results, regardless of the
// position of other results.
// CHECK-LABEL: func.func @test_func_mixed_results
// CHECK-SAME: (%[[SRET:.*]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[ARG:.*]]: !arc.ref<!hw.array<2xi32>, readonly>, %[[X:.*]]: i32) -> i32
// CHECK-NEXT: arc.ref.copy %[[SRET]], %[[ARG]]
// CHECK-NEXT: return %[[X]] : i32
func.func @test_func_mixed_results(%a: !hw.array<2xi32>, %x: i32) -> (i32, !hw.array<2xi32>) {
  return %x, %a : i32, !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_call_mixed_results
// CHECK-SAME: (%[[SRET:.*]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[ARG:.*]]: !arc.ref<!hw.array<2xi32>, readonly>, %[[X:.*]]: i32) -> i32
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: %[[Y:.*]] = call @test_func_mixed_results(%[[BUF]], %[[ARG]], %[[X]]) : (!arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, readonly>, i32) -> i32
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[SRET]], %[[BUFV]]
// CHECK-NEXT: return %[[Y]] : i32
func.func @test_call_mixed_results(%a: !hw.array<2xi32>, %x: i32) -> (i32, !hw.array<2xi32>) {
  %0:2 = func.call @test_func_mixed_results(%a, %x) : (!hw.array<2xi32>, i32) -> (i32, !hw.array<2xi32>)
  return %0#0, %0#1 : i32, !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_aggregate_constant
// CHECK-SAME: (%[[ARG0:.*]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}) {
// Constants are borrowed from their global without a copy.
// CHECK-NEXT: %[[GLOBAL:.*]] = arc.ref.get_global @[[CONST]] : !arc.ref<!hw.array<2xi32>, readonly>
// CHECK-NEXT: arc.ref.copy %[[ARG0]], %[[GLOBAL]]
// CHECK-NEXT: return{{$}}
func.func @test_aggregate_constant() -> !hw.array<2xi32> {
  %0 = hw.aggregate_constant [0 : i32, 1 : i32] : !hw.array<2xi32>
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_aggregate_constant_dedup
// CHECK: arc.ref.get_global @[[CONST]] : !arc.ref<!hw.array<2xi32>, readonly>
func.func @test_aggregate_constant_dedup() -> !hw.array<2xi32> {
  %0 = hw.aggregate_constant [0 : i32, 1 : i32] : !hw.array<2xi32>
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_array_get
// CHECK-SAME: (%[[ARG0:.*]]: !arc.ref<!hw.array<2xi32>, readonly>, %[[ARG1:.*]]: i1) -> i32
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[ARG1]] : i1 to index
// CHECK-NEXT: %[[ELEM:.*]] = arc.ref.array_element %[[ARG0]][%[[IDX]]] : !arc.ref<!hw.array<2xi32>, readonly>
// CHECK-NEXT: %[[GET:.*]] = arc.ref.load %[[ELEM]] : !arc.ref<i32, readonly>
// CHECK-NEXT: return %[[GET]] : i32
func.func @test_array_get(%a: !hw.array<2xi32>, %b: i1) -> i32 {
  %0 = hw.array_get %a[%b] : !hw.array<2xi32>, i1
  return %0 : i32
}

// The input is copied before injecting, since it may still be used.
// CHECK-LABEL: func.func @test_array_inject
// CHECK-SAME: (%[[ARG0:.*]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[ARG1:.*]]: !arc.ref<!hw.array<2xi32>, readonly>, %[[ARG2:.*]]: i1, %[[ARG3:.*]]: i32) {
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: arc.ref.copy %[[BUF]], %[[ARG1]] : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, readonly>
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[ARG2]] : i1 to index
// CHECK-NEXT: %[[ELEM:.*]] = arc.ref.array_element %[[BUF]][%[[IDX]]] : !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: arc.ref.store %[[ARG3]], %[[ELEM]] : !arc.ref<i32, local>
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[ARG0]], %[[BUFV]]
// CHECK-NEXT: return{{$}}
func.func @test_array_inject(%a: !hw.array<2xi32>, %b: i1, %c: i32) -> !hw.array<2xi32> {
  %0 = hw.array_inject %a[%b], %c : !hw.array<2xi32>, i1
  return %0 : !hw.array<2xi32>
}

// Slices that may extend beyond the end of the input are clamped.
// CHECK-LABEL: func.func @test_array_slice
// CHECK-SAME: (%[[ARG0:.*]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[ARG1:.*]]: !arc.ref<!hw.array<4xi32>, readonly>, %[[ARG2:.*]]: i2) {
// CHECK-NEXT: %[[MAX:.*]] = hw.constant -2 : i2
// CHECK-NEXT: %[[INB:.*]] = comb.icmp ule %[[ARG2]], %[[MAX]] : i2
// CHECK-NEXT: %[[LOW:.*]] = comb.mux %[[INB]], %[[ARG2]], %[[MAX]] : i2
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[LOW]] : i2 to index
// CHECK-NEXT: %[[SLICE:.*]] = arc.ref.array_slice %[[ARG1]][%[[IDX]]] : !arc.ref<!hw.array<4xi32>, readonly> -> !arc.ref<!hw.array<2xi32>, readonly>
// CHECK-NEXT: arc.ref.copy %[[ARG0]], %[[SLICE]] : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, readonly>
// CHECK-NEXT: return{{$}}
func.func @test_array_slice(%a: !hw.array<4xi32>, %b: i2) -> !hw.array<2xi32> {
  %0 = hw.array_slice %a[%b] : (!hw.array<4xi32>) -> !hw.array<2xi32>
  return %0 : !hw.array<2xi32>
}

// No clamp is needed if the index cannot exceed the last valid low index.
// CHECK-LABEL: func.func @test_array_slice_in_bounds
// CHECK-SAME: (%[[ARG0:.*]]: !arc.ref<!hw.array<1xi32>, local> {arc.sret}, %[[ARG1:.*]]: !arc.ref<!hw.array<4xi32>, readonly>, %[[ARG2:.*]]: i2) {
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[ARG2]] : i2 to index
// CHECK-NEXT: arc.ref.array_slice %[[ARG1]][%[[IDX]]]
func.func @test_array_slice_in_bounds(%a: !hw.array<4xi32>, %b: i2) -> !hw.array<1xi32> {
  %0 = hw.array_slice %a[%b] : (!hw.array<4xi32>) -> !hw.array<1xi32>
  return %0 : !hw.array<1xi32>
}

// CHECK-LABEL: func.func @test_array_concat
// CHECK-SAME: (%[[ARG0:.*]]: !arc.ref<!hw.array<4xi32>, local> {arc.sret}, %[[ARG1:.*]]: !arc.ref<!hw.array<2xi32>, readonly>, %[[ARG2:.*]]: !arc.ref<!hw.array<2xi32>, readonly>) {
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<4xi32>, local>
// CHECK-NEXT: %[[C2:.*]] = arith.constant 2 : index
// CHECK-NEXT: %[[S2:.*]] = arc.ref.array_slice %[[BUF]][%[[C2]]] : !arc.ref<!hw.array<4xi32>, local> -> !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: arc.ref.copy %[[S2]], %[[ARG1]] : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, readonly>
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : index
// CHECK-NEXT: %[[S0:.*]] = arc.ref.array_slice %[[BUF]][%[[C0]]] : !arc.ref<!hw.array<4xi32>, local> -> !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: arc.ref.copy %[[S0]], %[[ARG2]] : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, readonly>
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[ARG0]], %[[BUFV]]
// CHECK-NEXT: return{{$}}
func.func @test_array_concat(%a: !hw.array<2xi32>, %b: !hw.array<2xi32>) -> !hw.array<4xi32> {
  %0 = hw.array_concat %a, %b : !hw.array<2xi32>, !hw.array<2xi32>
  return %0 : !hw.array<4xi32>
}

// Elements are listed from the highest to the lowest index.
// CHECK-LABEL: func.func @test_array_create
// CHECK-SAME: (%[[ARG0:.*]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[ARG1:.*]]: i32, %[[ARG2:.*]]: i32) {
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: %[[C1:.*]] = arith.constant 1 : index
// CHECK-NEXT: %[[E1:.*]] = arc.ref.array_element %[[BUF]][%[[C1]]] : !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: arc.ref.store %[[ARG1]], %[[E1]] : !arc.ref<i32, local>
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : index
// CHECK-NEXT: %[[E0:.*]] = arc.ref.array_element %[[BUF]][%[[C0]]] : !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: arc.ref.store %[[ARG2]], %[[E0]] : !arc.ref<i32, local>
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[ARG0]], %[[BUFV]]
// CHECK-NEXT: return{{$}}
func.func @test_array_create(%a: i32, %b: i32) -> !hw.array<2xi32> {
  %0 = hw.array_create %a, %b : i32
  return %0 : !hw.array<2xi32>
}

// States keep their array type.
// CHECK-LABEL: func.func @test_storage_get
// CHECK-SAME: -> !arc.ref<!hw.array<2xi32>, state>
// CHECK-NEXT: %[[STATE:.*]] = arc.context.state %arg0 : !arc.ref<!hw.struct<s: !hw.array<2xi32>>, state>
// CHECK-NEXT: %[[FIELD:.*]] = arc.ref.field %[[STATE]]["s"] : !arc.ref<!hw.struct<s: !hw.array<2xi32>>, state>
// CHECK-NEXT: return %[[FIELD]] : !arc.ref<!hw.array<2xi32>, state>
func.func @test_storage_get(%a: !arc.context) -> !arc.ref<!hw.array<2xi32>, state> {
  %state0 = arc.context.state %a : !arc.ref<!hw.struct<s: !hw.array<2xi32>>, state>
  %0 = arc.ref.field %state0["s"] : !arc.ref<!hw.struct<s: !hw.array<2xi32>>, state>
  return %0 : !arc.ref<!hw.array<2xi32>, state>
}

// CHECK-LABEL: func.func @test_mux
// CHECK-NEXT: %[[S:.*]] = arith.select %arg3, %arg1, %arg2 : !arc.ref<!hw.array<2xi32>, readonly>
// CHECK-NEXT: arc.ref.copy %arg0, %[[S]]
// CHECK-NEXT: return{{$}}
func.func @test_mux(%a: !hw.array<2xi32>, %b: !hw.array<2xi32>, %c: i1) -> !hw.array<2xi32> {
  %r = comb.mux %c, %a, %b : !hw.array<2xi32>
  return %r : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_alloc_state
// CHECK: arc.alloc_state : !arc.ref<!hw.array<2xi32>, state>
func.func @test_alloc_state(%arg0: !arc.context) -> !arc.ref<!hw.array<2xi32>, state> {
  %0 = arc.alloc_state : !arc.ref<!hw.array<2xi32>, state>
  return %0 : !arc.ref<!hw.array<2xi32>, state>
}

// A state read copies the state into a local buffer.
// CHECK-LABEL: func.func @test_state_read
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: arc.ref.copy %[[BUF]], %arg1 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, state>
// CHECK-NEXT: %[[V:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %arg0, %[[V]]
// CHECK-NEXT: return{{$}}
func.func @test_state_read(%arg0: !arc.ref<!hw.array<2xi32>, state>) -> !hw.array<2xi32> {
  %0 = arc.ref.load %arg0 : !arc.ref<!hw.array<2xi32>, state>
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_state_write
// CHECK-NEXT: arc.ref.copy %arg0, %arg1 : !arc.ref<!hw.array<2xi32>, state>, !arc.ref<!hw.array<2xi32>, readonly>
func.func @test_state_write(%arg0: !arc.ref<!hw.array<2xi32>, state>, %arg1: !hw.array<2xi32>) {
  arc.ref.store %arg1, %arg0 : !arc.ref<!hw.array<2xi32>, state>
  return
}

// CHECK-LABEL: func.func @test_struct_create
// CHECK-SAME: (%[[SRET:.*]]: !arc.ref<!hw.struct<a: i1, b: !hw.array<2xi8>>, local> {arc.sret}, %[[A:.*]]: i1, %[[B:.*]]: !arc.ref<!hw.array<2xi8>, readonly>) {
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.struct<a: i1, b: !hw.array<2xi8>>, local>
// CHECK-NEXT: %[[FA:.*]] = arc.ref.field %[[BUF]]["a"]
// CHECK-NEXT: arc.ref.store %[[A]], %[[FA]] : !arc.ref<i1, local>
// CHECK-NEXT: %[[FB:.*]] = arc.ref.field %[[BUF]]["b"]
// CHECK-NEXT: arc.ref.copy %[[FB]], %[[B]]
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[SRET]], %[[BUFV]]
// CHECK-NEXT: return{{$}}
func.func @test_struct_create(%a: i1, %b: !hw.array<2xi8>) -> !hw.struct<a: i1, b: !hw.array<2xi8>> {
  %0 = hw.struct_create (%a, %b) : !hw.struct<a: i1, b: !hw.array<2xi8>>
  return %0 : !hw.struct<a: i1, b: !hw.array<2xi8>>
}

// Leaf fields are loaded, aggregate fields are accessed in place.
// CHECK-LABEL: func.func @test_struct_extract
// CHECK-NEXT: %[[FA:.*]] = arc.ref.field %arg0["a"]
// CHECK-NEXT: %[[A:.*]] = arc.ref.load %[[FA]] : !arc.ref<i1, readonly>
// CHECK-NEXT: %[[FB:.*]] = arc.ref.field %arg0["b"]
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %arg1
// CHECK-NEXT: %[[E:.*]] = arc.ref.array_element %[[FB]][%[[IDX]]]
// CHECK-NEXT: %[[B:.*]] = arc.ref.load %[[E]] : !arc.ref<i8, readonly>
// CHECK-NEXT: return %[[A]], %[[B]]
func.func @test_struct_extract(%a: !hw.struct<a: i1, b: !hw.array<2xi8>>, %i: i1) -> (i1, i8) {
  %0 = hw.struct_extract %a["a"] : !hw.struct<a: i1, b: !hw.array<2xi8>>
  %1 = hw.struct_extract %a["b"] : !hw.struct<a: i1, b: !hw.array<2xi8>>
  %2 = hw.array_get %1[%i] : !hw.array<2xi8>, i1
  return %0, %2 : i1, i8
}

// CHECK-LABEL: func.func @test_struct_explode
// CHECK-NEXT: %[[FA:.*]] = arc.ref.field %arg0["a"]
// CHECK-NEXT: %[[A:.*]] = arc.ref.load %[[FA]] : !arc.ref<i1, readonly>
// CHECK-NEXT: %[[FB:.*]] = arc.ref.field %arg0["b"]
// CHECK-NEXT: %[[B:.*]] = arc.ref.load %[[FB]] : !arc.ref<i8, readonly>
// CHECK-NEXT: return %[[A]], %[[B]]
func.func @test_struct_explode(%a: !hw.struct<a: i1, b: i8>) -> (i1, i8) {
  %0, %1 = hw.struct_explode %a : !hw.struct<a: i1, b: i8>
  return %0, %1 : i1, i8
}

// CHECK-LABEL: func.func @test_struct_inject
// CHECK-SAME: (%[[SRET:.*]]: !arc.ref<!hw.struct<a: i1, b: i8>, local> {arc.sret}, %[[S:.*]]: !arc.ref<!hw.struct<a: i1, b: i8>, readonly>, %[[V:.*]]: i8) {
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.struct<a: i1, b: i8>, local>
// CHECK-NEXT: arc.ref.copy %[[BUF]], %[[S]]
// CHECK-NEXT: %[[FB:.*]] = arc.ref.field %[[BUF]]["b"]
// CHECK-NEXT: arc.ref.store %[[V]], %[[FB]] : !arc.ref<i8, local>
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[SRET]], %[[BUFV]]
// CHECK-NEXT: return{{$}}
func.func @test_struct_inject(%a: !hw.struct<a: i1, b: i8>, %b: i8) -> !hw.struct<a: i1, b: i8> {
  %0 = hw.struct_inject %a["b"], %b : !hw.struct<a: i1, b: i8>
  return %0 : !hw.struct<a: i1, b: i8>
}

// CHECK-LABEL: func.func @test_struct_constant
// CHECK-NEXT: %[[G:.*]] = arc.ref.get_global @[[SCONST]]
// CHECK-NEXT: %[[F:.*]] = arc.ref.field %[[G]]["b"]
// CHECK-NEXT: arith.index_castui
// CHECK-NEXT: %[[E:.*]] = arc.ref.array_element %[[F]]
// CHECK-NEXT: arc.ref.load %[[E]] : !arc.ref<i8, readonly>
func.func @test_struct_constant(%i: i1) -> i8 {
  %0 = hw.aggregate_constant [true, [1 : i8, 2 : i8]] : !hw.struct<a: i1, b: !hw.array<2xi8>>
  %1 = hw.struct_extract %0["b"] : !hw.struct<a: i1, b: !hw.array<2xi8>>
  %2 = hw.array_get %1[%i] : !hw.array<2xi8>, i1
  return %2 : i8
}

// Poison aggregates are uninitialized buffers.
// CHECK-LABEL: func.func @test_poison
// CHECK-NEXT: %[[A:.*]] = arc.ref.alloc : !arc.ref<!hw.struct<a: i1>, local>
// CHECK-NEXT: %[[V:.*]] = arc.ref.kind_cast %[[A]]
// CHECK-NEXT: %[[F:.*]] = arc.ref.field %[[V]]["a"]
// CHECK-NEXT: arc.ref.load %[[F]] : !arc.ref<i1, readonly>
func.func @test_poison() -> i1 {
  %0 = ub.poison : !hw.struct<a: i1>
  %1 = hw.struct_extract %0["a"] : !hw.struct<a: i1>
  return %1 : i1
}

// Nested arrays are bufferized as a whole.
// CHECK-LABEL: func.func @test_nested_array_arg
// CHECK-SAME: (%arg0: !arc.ref<!hw.array<3xarray<2xi32>>, local> {arc.sret}, %arg1: !arc.ref<!hw.array<3xarray<2xi32>>, readonly>) {
// CHECK-NEXT: arc.ref.copy %arg0, %arg1
// CHECK-NEXT: return{{$}}
func.func @test_nested_array_arg(%a: !hw.array<3x!hw.array<2xi32>>) -> !hw.array<3x!hw.array<2xi32>> {
  return %a : !hw.array<3x!hw.array<2xi32>>
}

// Aggregate elements are used in place if the index cannot be out of bounds.
// CHECK-LABEL: func.func @test_nested_array_get_in_bounds
// CHECK-SAME: (%[[SRET:.*]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[ARG1:.*]]: !arc.ref<!hw.array<4xarray<2xi32>>, readonly>, %[[ARG2:.*]]: i2) {
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[ARG2]] : i2 to index
// CHECK-NEXT: %[[ELEM:.*]] = arc.ref.array_element %[[ARG1]][%[[IDX]]]
// CHECK-NEXT: arc.ref.copy %[[SRET]], %[[ELEM]]
// CHECK-NEXT: return{{$}}
func.func @test_nested_array_get_in_bounds(%a: !hw.array<4x!hw.array<2xi32>>, %b: i2) -> !hw.array<2xi32> {
  %0 = hw.array_get %a[%b] : !hw.array<4x!hw.array<2xi32>>, i2
  return %0 : !hw.array<2xi32>
}

// Otherwise they are copied, and zeroed if the index is out of bounds.
// CHECK-LABEL: func.func @test_nested_array_get
// CHECK-SAME: (%[[SRET:.*]]: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %[[ARG1:.*]]: !arc.ref<!hw.array<3xarray<2xi32>>, readonly>, %[[ARG2:.*]]: i2) {
// CHECK-NEXT: %[[C3:.*]] = hw.constant -1 : i2
// CHECK-NEXT: %[[INB:.*]] = comb.icmp ult %[[ARG2]], %[[C3]] : i2
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[ARG2]] : i2 to index
// CHECK-NEXT: %[[ELEM:.*]] = arc.ref.array_element %[[ARG1]][%[[IDX]]]
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<2xi32>, local>
// CHECK-NEXT: scf.if %[[INB]] {
// CHECK-NEXT:   arc.ref.copy %[[BUF]], %[[ELEM]]
// CHECK-NEXT: } else {
// CHECK-NEXT:   arc.ref.zero %[[BUF]]
// CHECK-NEXT: }
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[SRET]], %[[BUFV]]
// CHECK-NEXT: return{{$}}
func.func @test_nested_array_get(%a: !hw.array<3x!hw.array<2xi32>>, %b: i2) -> !hw.array<2xi32> {
  %0 = hw.array_get %a[%b] : !hw.array<3x!hw.array<2xi32>>, i2
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: func.func @test_nested_array_create
// CHECK-SAME: (%[[SRET:.*]]: !arc.ref<!hw.array<3xarray<2xi32>>, local> {arc.sret}, %[[ARG1:.*]]: !arc.ref<!hw.array<2xi32>, readonly>, %[[ARG2:.*]]: !arc.ref<!hw.array<2xi32>, readonly>, %[[ARG3:.*]]: !arc.ref<!hw.array<2xi32>, readonly>) {
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<3xarray<2xi32>>, local>
// CHECK-NEXT: %[[C2:.*]] = arith.constant 2 : index
// CHECK-NEXT: %[[E2:.*]] = arc.ref.array_element %[[BUF]][%[[C2]]]
// CHECK-NEXT: arc.ref.copy %[[E2]], %[[ARG1]]
// CHECK-NEXT: %[[C1:.*]] = arith.constant 1 : index
// CHECK-NEXT: %[[E1:.*]] = arc.ref.array_element %[[BUF]][%[[C1]]]
// CHECK-NEXT: arc.ref.copy %[[E1]], %[[ARG2]]
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : index
// CHECK-NEXT: %[[E0:.*]] = arc.ref.array_element %[[BUF]][%[[C0]]]
// CHECK-NEXT: arc.ref.copy %[[E0]], %[[ARG3]]
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[SRET]], %[[BUFV]]
// CHECK-NEXT: return{{$}}
func.func @test_nested_array_create(%a: !hw.array<2xi32>, %b: !hw.array<2xi32>, %c: !hw.array<2xi32>) -> !hw.array<3x!hw.array<2xi32>> {
  %0 = hw.array_create %a, %b, %c : !hw.array<2xi32>
  return %0 : !hw.array<3x!hw.array<2xi32>>
}

// Out-of-bounds writes are dropped.
// CHECK-LABEL: func.func @test_nested_array_inject
// CHECK-SAME: (%[[SRET:.*]]: !arc.ref<!hw.array<3xarray<2xi32>>, local> {arc.sret}, %[[ARG1:.*]]: !arc.ref<!hw.array<3xarray<2xi32>>, readonly>, %[[ARG2:.*]]: i2, %[[ARG3:.*]]: !arc.ref<!hw.array<2xi32>, readonly>) {
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<3xarray<2xi32>>, local>
// CHECK-NEXT: arc.ref.copy %[[BUF]], %[[ARG1]]
// CHECK-NEXT: %[[C3:.*]] = hw.constant -1 : i2
// CHECK-NEXT: %[[INB:.*]] = comb.icmp ult %[[ARG2]], %[[C3]] : i2
// CHECK-NEXT: scf.if %[[INB]] {
// CHECK-NEXT:   %[[IDX:.*]] = arith.index_castui %[[ARG2]] : i2 to index
// CHECK-NEXT:   %[[ELEM:.*]] = arc.ref.array_element %[[BUF]][%[[IDX]]]
// CHECK-NEXT:   arc.ref.copy %[[ELEM]], %[[ARG3]]
// CHECK-NEXT: }
// CHECK-NEXT: %[[BUFV:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %[[SRET]], %[[BUFV]]
// CHECK-NEXT: return{{$}}
func.func @test_nested_array_inject(%a: !hw.array<3x!hw.array<2xi32>>, %b: i2, %c: !hw.array<2xi32>) -> !hw.array<3x!hw.array<2xi32>> {
  %0 = hw.array_inject %a[%b], %c : !hw.array<3x!hw.array<2xi32>>, i2
  return %0 : !hw.array<3x!hw.array<2xi32>>
}

// Out-of-bounds reads of leaf elements produce zero. The load uses index zero
// instead, since loading out of bounds is undefined.
// CHECK-LABEL: func.func @test_array_get_out_of_bounds
// CHECK-SAME: (%[[ARG0:.*]]: !arc.ref<!hw.array<3xi32>, readonly>, %[[ARG1:.*]]: i2) -> i32
// CHECK-NEXT: %[[C3:.*]] = hw.constant -1 : i2
// CHECK-NEXT: %[[INB:.*]] = comb.icmp ult %[[ARG1]], %[[C3]] : i2
// CHECK-NEXT: %[[C0:.*]] = hw.constant 0 : i2
// CHECK-NEXT: %[[SAFE:.*]] = comb.mux %[[INB]], %[[ARG1]], %[[C0]] : i2
// CHECK-NEXT: %[[IDX:.*]] = arith.index_castui %[[SAFE]] : i2 to index
// CHECK-NEXT: %[[ELEM:.*]] = arc.ref.array_element %[[ARG0]][%[[IDX]]]
// CHECK-NEXT: %[[V:.*]] = arc.ref.load %[[ELEM]] : !arc.ref<i32, readonly>
// CHECK-NEXT: %[[ZERO:.*]] = hw.constant 0 : i32
// CHECK-NEXT: %[[R:.*]] = comb.mux %[[INB]], %[[V]], %[[ZERO]] : i32
// CHECK-NEXT: return %[[R]] : i32
func.func @test_array_get_out_of_bounds(%a: !hw.array<3xi32>, %b: i2) -> i32 {
  %0 = hw.array_get %a[%b] : !hw.array<3xi32>, i2
  return %0 : i32
}

// CHECK-LABEL: func.func @test_arith_select
// CHECK-NEXT: %[[S:.*]] = arith.select %arg3, %arg1, %arg2 : !arc.ref<!hw.struct<a: i1>, readonly>
// CHECK-NEXT: arc.ref.copy %arg0, %[[S]]
func.func @test_arith_select(%a: !hw.struct<a: i1>, %b: !hw.struct<a: i1>, %c: i1) -> !hw.struct<a: i1> {
  %0 = arith.select %c, %a, %b : !hw.struct<a: i1>
  return %0 : !hw.struct<a: i1>
}

// Struct states are read into a fresh buffer and written by copying.
// CHECK-LABEL: func.func @test_struct_state
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.struct<a: i1, b: i8>, local>
// CHECK-NEXT: arc.ref.copy %[[BUF]], %arg0
// CHECK-NEXT: %[[V:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT: arc.ref.copy %arg1, %[[V]]
func.func @test_struct_state(%a: !arc.ref<!hw.struct<a: i1, b: i8>, state>, %b: !arc.ref<!hw.struct<a: i1, b: i8>, state>) {
  %0 = arc.ref.load %a : !arc.ref<!hw.struct<a: i1, b: i8>, state>
  arc.ref.store %0, %b : !arc.ref<!hw.struct<a: i1, b: i8>, state>
  return
}

// Every aggregate result gets an sret argument, in result order. Declarations
// are converted as well.
// CHECK-LABEL: func.func private @test_mixed_results_callee
// CHECK-SAME: (!arc.ref<!hw.array<2xi8>, local> {arc.sret}, !arc.ref<!hw.struct<a: i1>, local> {arc.sret}, i8) -> i8
func.func private @test_mixed_results_callee(i8) -> (i8, !hw.array<2xi8>, !hw.struct<a: i1>)

// CHECK-LABEL: func.func @test_mixed_results
// CHECK-SAME: (%[[SRET:.*]]: !arc.ref<!hw.struct<a: i1>, local> {arc.sret}, %[[ARG:.*]]: i8) {
// CHECK-NEXT: %[[BUF0:.*]] = arc.ref.alloc : !arc.ref<!hw.array<2xi8>, local>
// CHECK-NEXT: %[[BUF1:.*]] = arc.ref.alloc : !arc.ref<!hw.struct<a: i1>, local>
// CHECK-NEXT: call @test_mixed_results_callee(%[[BUF0]], %[[BUF1]], %[[ARG]])
// CHECK-NEXT: arc.ref.kind_cast %[[BUF0]]
// CHECK-NEXT: %[[BUF1V:.*]] = arc.ref.kind_cast %[[BUF1]]
// CHECK-NEXT: arc.ref.copy %[[SRET]], %[[BUF1V]]
// CHECK-NEXT: return{{$}}
func.func @test_mixed_results(%a: i8) -> !hw.struct<a: i1> {
  %0:3 = func.call @test_mixed_results_callee(%a) : (i8) -> (i8, !hw.array<2xi8>, !hw.struct<a: i1>)
  return %0#2 : !hw.struct<a: i1>
}

// References are threaded through unstructured control flow.
// CHECK-LABEL: func.func @test_cf_merge
// CHECK:       ^bb1:
// CHECK:         %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<2xi8>, local>
// CHECK:         %[[V:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT:    cf.br ^bb3(%[[V]] : !arc.ref<!hw.array<2xi8>, readonly>)
// CHECK:       ^bb2:
// CHECK-NEXT:    cf.br ^bb3(%arg2 : !arc.ref<!hw.array<2xi8>, readonly>)
// CHECK:       ^bb3(%[[R:.*]]: !arc.ref<!hw.array<2xi8>, readonly>):
// CHECK-NEXT:    arc.ref.copy %arg0, %[[R]]
func.func @test_cf_merge(%c: i1, %a: !hw.array<2xi8>, %b: i8) -> !hw.array<2xi8> {
  cf.cond_br %c, ^bb1, ^bb2
^bb1:
  %i = hw.constant 0 : i1
  %0 = hw.array_inject %a[%i], %b : !hw.array<2xi8>, i1
  cf.br ^bb3(%0 : !hw.array<2xi8>)
^bb2:
  cf.br ^bb3(%a : !hw.array<2xi8>)
^bb3(%r: !hw.array<2xi8>):
  return %r : !hw.array<2xi8>
}

// CHECK-LABEL: func.func @test_cf_loop
// CHECK:       ^bb1(%{{.*}}: i8, %[[S:.*]]: !arc.ref<!hw.struct<x: i8, y: i8>, readonly>):
// CHECK:       ^bb2:
// CHECK:         %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.struct<x: i8, y: i8>, local>
// CHECK-NEXT:    arc.ref.copy %[[BUF]], %[[S]]
// CHECK:         %[[V:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK:         cf.br ^bb1(%{{.*}}, %[[V]] : i8, !arc.ref<!hw.struct<x: i8, y: i8>, readonly>)
func.func @test_cf_loop(%n: i8, %a: !hw.struct<x: i8, y: i8>) -> i8 {
  %c0 = hw.constant 0 : i8
  %c1 = hw.constant 1 : i8
  cf.br ^header(%c0, %a : i8, !hw.struct<x: i8, y: i8>)
^header(%i: i8, %s: !hw.struct<x: i8, y: i8>):
  %done = comb.icmp eq %i, %n : i8
  cf.cond_br %done, ^exit, ^body
^body:
  %x = hw.struct_extract %s["x"] : !hw.struct<x: i8, y: i8>
  %x1 = comb.add %x, %c1 : i8
  %s1 = hw.struct_inject %s["x"], %x1 : !hw.struct<x: i8, y: i8>
  %i1 = comb.add %i, %c1 : i8
  cf.br ^header(%i1, %s1 : i8, !hw.struct<x: i8, y: i8>)
^exit:
  %r = hw.struct_extract %s["x"] : !hw.struct<x: i8, y: i8>
  return %r : i8
}

// Structured control flow is converted in place.
// CHECK-LABEL: func.func @test_scf_if
// CHECK-NEXT:    %[[R:.*]] = scf.if %arg0 -> (!arc.ref<!hw.array<2xi8>, readonly>) {
// CHECK-NEXT:      scf.yield %arg1 : !arc.ref<!hw.array<2xi8>, readonly>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.yield %arg2 : !arc.ref<!hw.array<2xi8>, readonly>
// CHECK-NEXT:    }
// CHECK:         arc.ref.array_element %[[R]]
func.func @test_scf_if(%c: i1, %a: !hw.array<2xi8>, %b: !hw.array<2xi8>) -> i8 {
  %0 = scf.if %c -> !hw.array<2xi8> {
    scf.yield %a : !hw.array<2xi8>
  } else {
    scf.yield %b : !hw.array<2xi8>
  }
  %i = hw.constant 0 : i1
  %1 = hw.array_get %0[%i] : !hw.array<2xi8>, i1
  return %1 : i8
}

// CHECK-LABEL: func.func @test_scf_for
// CHECK:         %[[R:.*]] = scf.for {{.*}} iter_args(%[[S:.*]] = %arg0) -> (!arc.ref<!hw.struct<x: i8>, readonly>) {
// CHECK:           %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.struct<x: i8>, local>
// CHECK-NEXT:      arc.ref.copy %[[BUF]], %[[S]]
// CHECK:           %[[V:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK-NEXT:      scf.yield %[[V]] : !arc.ref<!hw.struct<x: i8>, readonly>
// CHECK:         arc.ref.field %[[R]]["x"]
func.func @test_scf_for(%a: !hw.struct<x: i8>, %n: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c1_i8 = hw.constant 1 : i8
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %a) -> !hw.struct<x: i8> {
    %x = hw.struct_extract %s["x"] : !hw.struct<x: i8>
    %x1 = comb.add %x, %c1_i8 : i8
    %s1 = hw.struct_inject %s["x"], %x1 : !hw.struct<x: i8>
    scf.yield %s1 : !hw.struct<x: i8>
  }
  %x = hw.struct_extract %r["x"] : !hw.struct<x: i8>
  return %x : i8
}

// The tag of a variant holds the alternative index plus one, or zero if the
// variant is valueless.
// CHECK-LABEL: func.func @test_variant_create
// CHECK-SAME: (%[[SA:.*]]: !arc.ref<!sim.variant<a: i8, b: !hw.struct<x: i16>>, local> {arc.sret}, %[[SB:.*]]: !arc.ref<!sim.variant<a: i8, b: !hw.struct<x: i16>>, local> {arc.sret}, %[[SN:.*]]: !arc.ref<!sim.variant<a: i8, b: !hw.struct<x: i16>>, local> {arc.sret}, %[[X:.*]]: i8, %[[S:.*]]: !arc.ref<!hw.struct<x: i16>, readonly>)
// CHECK:      %[[A:.*]] = arc.ref.alloc
// CHECK-NEXT: %[[TA:.*]] = arc.ref.variant_tag %[[A]]
// CHECK-NEXT: %[[C1:.*]] = hw.constant 1 : i8
// CHECK-NEXT: arc.ref.store %[[C1]], %[[TA]] : !arc.ref<i8, local>
// CHECK-NEXT: %[[PA:.*]] = arc.ref.field %[[A]]["a"]
// CHECK-NEXT: arc.ref.store %[[X]], %[[PA]] : !arc.ref<i8, local>
// CHECK-NEXT: arc.ref.kind_cast %[[A]]
// CHECK-NEXT: %[[B:.*]] = arc.ref.alloc
// CHECK-NEXT: %[[TB:.*]] = arc.ref.variant_tag %[[B]]
// CHECK-NEXT: %[[C2:.*]] = hw.constant 2 : i8
// CHECK-NEXT: arc.ref.store %[[C2]], %[[TB]] : !arc.ref<i8, local>
// CHECK-NEXT: %[[PB:.*]] = arc.ref.field %[[B]]["b"]
// CHECK-NEXT: arc.ref.copy %[[PB]], %[[S]]
// CHECK-NEXT: arc.ref.kind_cast %[[B]]
// CHECK-NEXT: %[[N:.*]] = arc.ref.alloc
// CHECK-NEXT: %[[TN:.*]] = arc.ref.variant_tag %[[N]]
// CHECK-NEXT: %[[C0:.*]] = hw.constant 0 : i8
// CHECK-NEXT: arc.ref.store %[[C0]], %[[TN]] : !arc.ref<i8, local>
func.func @test_variant_create(%x: i8, %s: !hw.struct<x: i16>) -> (!sim.variant<a: i8, b: !hw.struct<x: i16>>, !sim.variant<a: i8, b: !hw.struct<x: i16>>, !sim.variant<a: i8, b: !hw.struct<x: i16>>) {
  %0 = sim.variant_create "a", %x : !sim.variant<a: i8, b: !hw.struct<x: i16>>
  %1 = sim.variant_create "b", %s : !sim.variant<a: i8, b: !hw.struct<x: i16>>
  %2 = sim.valueless_variant : !sim.variant<a: i8, b: !hw.struct<x: i16>>
  return %0, %1, %2 : !sim.variant<a: i8, b: !hw.struct<x: i16>>, !sim.variant<a: i8, b: !hw.struct<x: i16>>, !sim.variant<a: i8, b: !hw.struct<x: i16>>
}

// CHECK-LABEL: func.func @test_variant_query
// CHECK-NEXT: %[[T0:.*]] = arc.ref.variant_tag %arg0
// CHECK-NEXT: %[[V0:.*]] = arc.ref.load %[[T0]] : !arc.ref<i8, readonly>
// CHECK-NEXT: %[[C2:.*]] = hw.constant 2 : i8
// CHECK-NEXT: %[[CONTAINS:.*]] = comb.icmp eq %[[V0]], %[[C2]] : i8
// CHECK-NEXT: %[[T1:.*]] = arc.ref.variant_tag %arg0
// CHECK-NEXT: %[[V1:.*]] = arc.ref.load %[[T1]] : !arc.ref<i8, readonly>
// CHECK-NEXT: %[[C0:.*]] = hw.constant 0 : i8
// CHECK-NEXT: %[[VALUELESS:.*]] = comb.icmp eq %[[V1]], %[[C0]] : i8
// CHECK-NEXT: %[[P:.*]] = arc.ref.field %arg0["a"]
// CHECK-NEXT: %[[A:.*]] = arc.ref.load %[[P]] : !arc.ref<i8, readonly>
// CHECK-NEXT: return %[[CONTAINS]], %[[VALUELESS]], %[[A]]
func.func @test_variant_query(%v: !sim.variant<a: i8, b: !hw.struct<x: i16>>) -> (i1, i1, i8) {
  %0 = sim.variant_contains "b", %v : !sim.variant<a: i8, b: !hw.struct<x: i16>>
  %1 = sim.variant_is_valueless %v : !sim.variant<a: i8, b: !hw.struct<x: i16>>
  %2 = sim.variant_extract %v["a"] : !sim.variant<a: i8, b: !hw.struct<x: i16>>
  return %0, %1, %2 : i1, i1, i8
}

// Aggregate results of `arc.execute` are written to buffers allocated outside
// the op, which are passed as trailing operands and used in place of the
// results.
// CHECK-LABEL: func.func @test_execute
// CHECK-NEXT: %[[BUF:.*]] = arc.ref.alloc : !arc.ref<!hw.array<2xi8>, local>
// CHECK-NEXT: %[[R:.*]] = arc.execute (%arg0, %arg1, %[[BUF]] : !arc.ref<!hw.array<2xi8>, readonly>, i8, !arc.ref<!hw.array<2xi8>, local>) -> (i8) {
// CHECK-NEXT: ^bb0(%[[A:.*]]: !arc.ref<!hw.array<2xi8>, readonly>, %[[X:.*]]: i8, %[[OUT:.*]]: !arc.ref<!hw.array<2xi8>, local>):
// CHECK:        %[[INJ:.*]] = arc.ref.alloc
// CHECK:        %[[INJV:.*]] = arc.ref.kind_cast %[[INJ]]
// CHECK-NEXT:   arc.ref.copy %[[OUT]], %[[INJV]]
// CHECK-NEXT:   arc.output %[[X]] : i8
// CHECK-NEXT: }
// CHECK-NEXT: %[[V:.*]] = arc.ref.kind_cast %[[BUF]]
// CHECK:      arc.ref.array_element %[[V]]
// CHECK:      return %[[R]],
func.func @test_execute(%a: !hw.array<2xi8>, %x: i8) -> (i8, i8) {
  %0:2 = arc.execute (%a, %x : !hw.array<2xi8>, i8) -> (i8, !hw.array<2xi8>) {
  ^bb0(%arg0: !hw.array<2xi8>, %arg1: i8):
    %i = hw.constant 0 : i1
    %1 = hw.array_inject %arg0[%i], %arg1 : !hw.array<2xi8>, i1
    arc.output %arg1, %1 : i8, !hw.array<2xi8>
  }
  %t = hw.constant 1 : i1
  %2 = hw.array_get %0#1[%t] : !hw.array<2xi8>, i1
  return %0#0, %2 : i8, i8
}

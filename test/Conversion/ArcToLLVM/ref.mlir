// RUN: circt-opt %s --arc-lower-layout --lower-arc-to-llvm --reconcile-unrealized-casts | FileCheck %s

// Globals hold their constant in the Arc data layout. Array element 0 and the
// first struct field are at the lowest address.
// CHECK: llvm.mlir.global internal constant @Const(dense<[-56, 1, 0, 0, 123, 0, 0, 0]> : tensor<8xi8>) {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<8 x i8>
// CHECK: llvm.mlir.global internal constant @StructConst(dense<[1, 0, 52, 18]> : tensor<4xi8>) {addr_space = 0 : i32, alignment = 2 : i64} : !llvm.array<4 x i8>

module attributes {dlti.dl_spec = #dlti.dl_spec<
  i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>,
  i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>,
  i64 = dense<64> : vector<2xi64>, i128 = dense<128> : vector<2xi64>>} {

arc.ref.global @Const : !hw.array<2xi32> = [123 : i32, 456 : i32]
arc.ref.global @StructConst : !hw.struct<a: i1, b: i16> = [true, 4660 : i16]

// CHECK-LABEL: @Types
// CHECK-SAME: %arg0: !llvm.ptr {llvm.dereferenceable = 8 : i64}
// CHECK-SAME: -> !llvm.ptr
func.func @Types(%arg0: !arc.ref<!hw.array<2xi32>, local>) -> !arc.ref<!hw.array<2xi32>, local> {
  return %arg0 : !arc.ref<!hw.array<2xi32>, local>
}

// CHECK-LABEL: @Alloc
// CHECK-NEXT: %[[C6:.*]] = llvm.mlir.constant(6 : i64)
// CHECK-NEXT: %[[A:.*]] = llvm.alloca %[[C6]] x i8 {alignment = 2 : i64}
// CHECK-NEXT: llvm.return %[[A]]
func.func @Alloc() -> !arc.ref<!hw.array<3xi16>, local> {
  %0 = arc.ref.alloc : !arc.ref<!hw.array<3xi16>, local>
  return %0 : !arc.ref<!hw.array<3xi16>, local>
}

// CHECK-LABEL: @ArrayElement
// CHECK-NEXT: %[[STRIDE:.*]] = llvm.mlir.constant(4 : i64)
// CHECK-NEXT: %[[OFF:.*]] = llvm.mul %arg1, %[[STRIDE]]
// CHECK-NEXT: %[[PTR:.*]] = llvm.getelementptr %arg0[%[[OFF]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK-NEXT: llvm.return %[[PTR]]
func.func @ArrayElement(%arg0: !arc.ref<!hw.array<4xi32>, local>, %idx: index) -> !arc.ref<i32, local> {
  %0 = arc.ref.array_element %arg0[%idx] : !arc.ref<!hw.array<4xi32>, local>
  return %0 : !arc.ref<i32, local>
}

// CHECK-LABEL: @ArraySlice
// CHECK-NEXT: %[[STRIDE:.*]] = llvm.mlir.constant(4 : i64)
// CHECK-NEXT: %[[OFF:.*]] = llvm.mul %arg1, %[[STRIDE]]
// CHECK-NEXT: %[[PTR:.*]] = llvm.getelementptr %arg0[%[[OFF]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK-NEXT: llvm.return %[[PTR]]
func.func @ArraySlice(%arg0: !arc.ref<!hw.array<4xi32>, local>, %idx: index) -> !arc.ref<!hw.array<2xi32>, local> {
  %0 = arc.ref.array_slice %arg0[%idx] : !arc.ref<!hw.array<4xi32>, local> -> !arc.ref<!hw.array<2xi32>, local>
  return %0 : !arc.ref<!hw.array<2xi32>, local>
}

// CHECK-LABEL: @LoadStore
// CHECK-NEXT: llvm.store %arg1, %arg0 <alignment = 4> : i32, !llvm.ptr
// CHECK-NEXT: %[[V:.*]] = llvm.load %arg0 <alignment = 4> : !llvm.ptr -> i32
// CHECK-NEXT: llvm.return %[[V]]
func.func @LoadStore(%arg0: !arc.ref<i32, local>, %arg1: i32) -> i32 {
  arc.ref.store %arg1, %arg0 : !arc.ref<i32, local>
  %0 = arc.ref.load %arg0 : !arc.ref<i32, local>
  return %0 : i32
}

// CHECK-LABEL: @Copy
// CHECK-NEXT: %[[C8:.*]] = llvm.mlir.constant(8 : i64)
// CHECK-NEXT: "llvm.intr.memmove"(%arg0, %arg1, %[[C8]])
func.func @Copy(%arg0: !arc.ref<!hw.array<2xi32>, local>, %arg1: !arc.ref<!hw.array<2xi32>, local>) {
  arc.ref.copy %arg0, %arg1 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return
}

// Allocations with deallocations become static allocas in the entry block, with
// lifetime markers in place of the original allocation and deallocation.
// CHECK-LABEL: @AllocDealloc
// CHECK-NEXT:   %[[C2:.*]] = llvm.mlir.constant(2 : i64)
// CHECK-NEXT:   %[[A:.*]] = llvm.alloca %[[C2]] x i8 {alignment = 2 : i64}
// CHECK-NEXT:   llvm.cond_br %arg0, ^[[BB1:.+]], ^[[BB2:.+]]
// CHECK-NEXT: ^[[BB1]]:
// CHECK-NEXT:   llvm.intr.lifetime.start %[[A]]
// CHECK-NEXT:   llvm.store %arg1, %[[A]]
// CHECK-NEXT:   llvm.intr.lifetime.end %[[A]]
func.func @AllocDealloc(%arg0: i1, %arg1: i16) {
  cf.cond_br %arg0, ^bb1, ^bb2
^bb1:
  %0 = arc.ref.alloc : !arc.ref<i16, local>
  arc.ref.store %arg1, %0 : !arc.ref<i16, local>
  arc.ref.dealloc %0 : !arc.ref<i16, local>
  cf.br ^bb2
^bb2:
  return
}

// The variant tag is at offset 0, the payload is aligned after it.
// CHECK-LABEL: @Variant
// CHECK-NEXT: %[[C1:.*]] = llvm.mlir.constant(1 : i8)
// CHECK-NEXT: llvm.store %[[C1]], %arg0 <alignment = 1> : i8, !llvm.ptr
// CHECK-NEXT: %[[P:.*]] = llvm.getelementptr %arg0[4] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: llvm.store %arg1, %[[P]] <alignment = 4> : i32, !llvm.ptr
func.func @Variant(%arg0: !arc.ref<!sim.variant<a: i32, b: i8>, local>, %arg1: i32) {
  %c1 = hw.constant 1 : i8
  %0 = arc.ref.variant_tag %arg0 : !arc.ref<!sim.variant<a: i32, b: i8>, local>
  arc.ref.store %c1, %0 : !arc.ref<i8, local>
  %1 = arc.ref.field %arg0["a"] : !arc.ref<!sim.variant<a: i32, b: i8>, local>
  arc.ref.store %arg1, %1 : !arc.ref<i32, local>
  return
}

// CHECK-LABEL: @Zero
// CHECK-NEXT: %[[ZERO:.*]] = llvm.mlir.constant(0 : i8)
// CHECK-NEXT: %[[C8:.*]] = llvm.mlir.constant(8 : i64)
// CHECK-NEXT: "llvm.intr.memset"(%arg0, %[[ZERO]], %[[C8]])
func.func @Zero(%arg0: !arc.ref<!hw.array<2xi32>, local>) {
  arc.ref.zero %arg0 : !arc.ref<!hw.array<2xi32>, local>
  return
}

// CHECK-LABEL: @GetGlobal
// CHECK-NEXT: %[[PTR:.*]] = llvm.mlir.addressof @Const : !llvm.ptr
// CHECK-NEXT: llvm.return %[[PTR]]
func.func @GetGlobal() -> !arc.ref<!hw.array<2xi32>, readonly> {
  %0 = arc.ref.get_global @Const : !arc.ref<!hw.array<2xi32>, readonly>
  return %0 : !arc.ref<!hw.array<2xi32>, readonly>
}

// Aggregates are loaded and stored leaf by leaf.
// CHECK-LABEL: @LoadArray
// CHECK-NEXT: %[[P:.*]] = llvm.mlir.poison : !llvm.array<2 x i32>
// CHECK-NEXT: %[[G0:.*]] = llvm.getelementptr %arg0[0] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[L0:.*]] = llvm.load %[[G0]] <alignment = 4> : !llvm.ptr -> i32
// CHECK-NEXT: %[[I0:.*]] = llvm.insertvalue %[[L0]], %[[P]][0]
// CHECK-NEXT: %[[G1:.*]] = llvm.getelementptr %arg0[4] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[L1:.*]] = llvm.load %[[G1]] <alignment = 4> : !llvm.ptr -> i32
// CHECK-NEXT: %[[I1:.*]] = llvm.insertvalue %[[L1]], %[[I0]][1]
// CHECK-NEXT: llvm.return %[[I1]]
func.func @LoadArray(%arg0: !arc.ref<!hw.array<2xi32>, local>) -> !hw.array<2xi32> {
  %0 = arc.ref.load %arg0 : !arc.ref<!hw.array<2xi32>, local>
  return %0 : !hw.array<2xi32>
}

// CHECK-LABEL: @StoreArray
// CHECK-NEXT: %[[G0:.*]] = llvm.getelementptr %arg0[0] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[V0:.*]] = llvm.extractvalue %arg1[0]
// CHECK-NEXT: llvm.store %[[V0]], %[[G0]] <alignment = 4> : i32, !llvm.ptr
// CHECK-NEXT: %[[G1:.*]] = llvm.getelementptr %arg0[4] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[V1:.*]] = llvm.extractvalue %arg1[1]
// CHECK-NEXT: llvm.store %[[V1]], %[[G1]] <alignment = 4> : i32, !llvm.ptr
func.func @StoreArray(%arg0: !arc.ref<!hw.array<2xi32>, local>, %arg1: !hw.array<2xi32>) {
  arc.ref.store %arg1, %arg0 : !arc.ref<!hw.array<2xi32>, local>
  return
}

// HWToLLVM reverses the fields of the LLVM struct.
// CHECK-LABEL: @LoadStruct
// CHECK-NEXT: %[[P:.*]] = llvm.mlir.poison : !llvm.struct<(i16, i1)>
// CHECK-NEXT: %[[G0:.*]] = llvm.getelementptr %arg0[0] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[L0:.*]] = llvm.load %[[G0]] <alignment = 1> : !llvm.ptr -> i1
// CHECK-NEXT: %[[I0:.*]] = llvm.insertvalue %[[L0]], %[[P]][1]
// CHECK-NEXT: %[[G1:.*]] = llvm.getelementptr %arg0[2] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[L1:.*]] = llvm.load %[[G1]] <alignment = 2> : !llvm.ptr -> i16
// CHECK-NEXT: %[[I1:.*]] = llvm.insertvalue %[[L1]], %[[I0]][0]
// CHECK-NEXT: llvm.return %[[I1]]
func.func @LoadStruct(%arg0: !arc.ref<!hw.struct<foo: i1, bar: i16>, local>) -> !hw.struct<foo: i1, bar: i16> {
  %0 = arc.ref.load %arg0 : !arc.ref<!hw.struct<foo: i1, bar: i16>, local>
  return %0 : !hw.struct<foo: i1, bar: i16>
}

// CHECK-LABEL: @StoreStruct
// CHECK-NEXT: %[[G0:.*]] = llvm.getelementptr %arg0[0] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[V0:.*]] = llvm.extractvalue %arg1[1]
// CHECK-NEXT: llvm.store %[[V0]], %[[G0]] <alignment = 1> : i1, !llvm.ptr
// CHECK-NEXT: %[[G1:.*]] = llvm.getelementptr %arg0[2] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[V1:.*]] = llvm.extractvalue %arg1[0]
// CHECK-NEXT: llvm.store %[[V1]], %[[G1]] <alignment = 2> : i16, !llvm.ptr
func.func @StoreStruct(%arg0: !arc.ref<!hw.struct<foo: i1, bar: i16>, local>, %arg1: !hw.struct<foo: i1, bar: i16>) {
  arc.ref.store %arg1, %arg0 : !arc.ref<!hw.struct<foo: i1, bar: i16>, local>
  return
}

// CHECK-LABEL: @Mux
// CHECK-NEXT: %[[R:.*]] = llvm.select %arg2, %arg0, %arg1 : i1, !llvm.ptr
// CHECK-NEXT: llvm.return %[[R]]
func.func @Mux(%arg0: !arc.ref<!hw.array<2xi32>, local>, %arg1: !arc.ref<!hw.array<2xi32>, local>, %arg2: i1) -> !arc.ref<!hw.array<2xi32>, local> {
  %0 = arith.select %arg2, %arg0, %arg1 : !arc.ref<!hw.array<2xi32>, local>
  return %0 : !arc.ref<!hw.array<2xi32>, local>
}

// An sret buffer does not alias any other argument.
// CHECK-LABEL: llvm.func @SRet
// CHECK-SAME: (%arg0: !llvm.ptr {llvm.dereferenceable = 8 : i64, llvm.noalias}, %arg1: !llvm.ptr {llvm.dereferenceable = 8 : i64})
func.func @SRet(%arg0: !arc.ref<!hw.array<2xi32>, local> {arc.sret}, %arg1: !arc.ref<!hw.array<2xi32>, local>) {
  arc.ref.copy %arg0, %arg1 : !arc.ref<!hw.array<2xi32>, local>, !arc.ref<!hw.array<2xi32>, local>
  return
}

}

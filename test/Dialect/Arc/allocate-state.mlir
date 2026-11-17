// RUN: circt-opt %s --arc-allocate-state=trace-taps=false | FileCheck %s --check-prefixes=CHECK,NOTAPS
// RUN: circt-opt %s --arc-allocate-state=trace-taps=true  | FileCheck %s --check-prefixes=CHECK,TAPS

// Use a fixed data layout similar to common 64-bit targets.
module attributes {dlti.dl_spec = #dlti.dl_spec<
  i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>,
  i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>,
  i64 = dense<64> : vector<2xi64>, i128 = dense<128> : vector<2xi64>>} {

// CHECK-LABEL: arc.model @test
// CHECK-SAME:  storageBytes 5797
// NOTAPS-NOT:  traceTaps
// TAPS-SAME:   traceTaps [#arc.trace_tap<i16, 5794, ["foo", "bar"]>, #arc.trace_tap<i1, 5796, ["baz"]>]
arc.model @test io !hw.modty<input x : i1, output y : i1> {
^bb0(%arg0: !arc.context):
  // CHECK-NEXT: ([[CTX:%.+]]: !arc.context):
  %0 = arc.alloc_state : !arc.ref<i1, state>
  arc.alloc_state : !arc.ref<i8, state>
  arc.alloc_state : !arc.ref<i16, state>
  arc.alloc_state : !arc.ref<i32, state>
  arc.alloc_state : !arc.ref<i64, state>
  arc.alloc_state : !arc.ref<i1, state> // make sure the current offset is not already 16-byte aligned
  arc.alloc_state : !arc.ref<i9001, state>
  %1 = arc.alloc_state : !arc.ref<i1, state>
  // CHECK-NEXT: arc.alloc_state {offset = 0 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 1 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 2 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 4 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 8 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 16 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 32 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 1168 : i32}
  arc.alloc_state {memory} : !arc.ref<!hw.array<4xi1>, state>
  arc.alloc_state {memory} : !arc.ref<!hw.array<4xi8>, state>
  arc.alloc_state {memory} : !arc.ref<!hw.array<4xi16>, state>
  arc.alloc_state {memory} : !arc.ref<!hw.array<4xi32>, state>
  arc.alloc_state {memory} : !arc.ref<!hw.array<4xi64>, state>
  arc.alloc_state {memory} : !arc.ref<!hw.array<4xi9001>, state>
  // CHECK-NEXT: arc.alloc_state {memory, offset = 1169 : i32} : !arc.ref<!hw.array<4xi1>, state>
  // CHECK-NEXT: arc.alloc_state {memory, offset = 1173 : i32} : !arc.ref<!hw.array<4xi8>, state>
  // CHECK-NEXT: arc.alloc_state {memory, offset = 1178 : i32} : !arc.ref<!hw.array<4xi16>, state>
  // CHECK-NEXT: arc.alloc_state {memory, offset = 1188 : i32} : !arc.ref<!hw.array<4xi32>, state>
  // CHECK-NEXT: arc.alloc_state {memory, offset = 1208 : i32} : !arc.ref<!hw.array<4xi64>, state>
  // CHECK-NEXT: arc.alloc_state {memory, offset = 1248 : i32} : !arc.ref<!hw.array<4xi9001>, state>
  arc.root_input "x" : !arc.ref<i1, state>
  arc.root_output "y" : !arc.ref<i1, state>
  // CHECK-NEXT: arc.root_input "x" {offset = 5792 : i32}
  // CHECK-NEXT: arc.root_output "y" {offset = 5793 : i32}
  %2 = arc.alloc_state {names = ["foo", "bar"]} : !arc.ref<i16, state>
  %3 = arc.alloc_state {name = "baz"} : !arc.ref<i1, state>
  // CHECK-NEXT: arc.alloc_state {names = ["foo", "bar"], offset = 5794 : i32}
  // CHECK-NEXT: arc.alloc_state {name = "baz", offset = 5796 : i32}

  // Each use of a state gets a local accessor.
  // CHECK-NEXT: arc.initial {
  arc.initial {
    // CHECK-NEXT: scf.execute_region {
    scf.execute_region {
      // CHECK-NEXT: [[STATE:%.+]] = arc.context.state_offset [[CTX]][0] : !arc.ref<i1, state>
      // CHECK-NEXT: arc.ref.load [[STATE]] : !arc.ref<i1, state>
      arc.ref.load %0 : !arc.ref<i1, state>
      // CHECK-NEXT: [[STATE:%.+]] = arc.context.state_offset [[CTX]][1168] : !arc.ref<i1, state>
      // CHECK-NEXT: arc.ref.load [[STATE]] : !arc.ref<i1, state>
      arc.ref.load %1 : !arc.ref<i1, state>
      scf.yield
    }
  }

  // CHECK: arc.initial {
  arc.initial {
    %cstCAFE = hw.constant 0xCAFE: i16
    %cstTrue = hw.constant 1 : i1
    // CHECK: [[STATE:%.+]] = arc.context.state_offset [[CTX]][5794] : !arc.ref<i16, state>
    // TAPS-NEXT:   arc.ref.store %{{.+}}, [[STATE]] tap @test[0] : !arc.ref<i16, state>
    // NOTAPS-NEXT: arc.ref.store %{{.+}}, [[STATE]] : !arc.ref<i16, state>
    arc.ref.store %cstCAFE, %2 : !arc.ref<i16, state>
    scf.execute_region {
      // CHECK: [[STATE:%.+]] = arc.context.state_offset [[CTX]][5796] : !arc.ref<i1, state>
      // TAPS-NEXT:   arc.ref.store %{{.+}}, [[STATE]] tap @test[1] : !arc.ref<i1, state>
      // NOTAPS-NEXT: arc.ref.store %{{.+}}, [[STATE]] : !arc.ref<i1, state>
      arc.ref.store %cstTrue, %3 : !arc.ref<i1, state>
      scf.yield
    }
  }
}

// CHECK-LABEL: arc.model @StructPadding
// CHECK-SAME:  storageBytes 4
arc.model @StructPadding io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // This !hw.struct is only 19 bits wide, but mapped to an !llvm.struct, each
  // field gets byte-aligned.
  arc.alloc_state : !arc.ref<!hw.struct<tag: i5, sign_ext: i1, offset: i3, size: i2>, state>
}

// CHECK-LABEL: arc.model @ArrayPadding
// CHECK-SAME:  storageBytes 4
arc.model @ArrayPadding io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // This !hw.array is only 18 bits wide, but mapped to an !llvm.array, each
  // element gets aligned to the next power-of-two.
  arc.alloc_state : !arc.ref<!hw.array<2xi9>, state>
}

// CHECK-LABEL: arc.model @UnionMaxVariant
// CHECK-SAME:  storageBytes 8
arc.model @UnionMaxVariant io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // A !hw.union is sized by its largest variant, not the sum of its variants,
  // so this allocates 8 bytes for the i64 rather than 9 for both fields.
  arc.alloc_state : !arc.ref<!hw.union<small: i8, big: i64>, state>
}

// CHECK-LABEL: arc.model @UnionVariantPadding
// CHECK-SAME:  storageBytes 2
arc.model @UnionVariantPadding io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // Like struct fields and array elements, each variant is widened to a byte
  // and aligned to a power of two: the i9 maps to 16 bits, giving 2 bytes.
  arc.alloc_state : !arc.ref<!hw.union<x: i9, y: i3>, state>
}

// CHECK-LABEL: arc.model @UnionOffset
// CHECK-SAME:  storageBytes 9
arc.model @UnionOffset io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // An explicit per-variant bit offset is honored when sizing the union: the
  // i8 sits at bit 64, requiring 9 bytes of storage.
  arc.alloc_state : !arc.ref<!hw.union<x: i8 offset 64, y: i8>, state>
}

// CHECK-LABEL: arc.model @UnionNested
// CHECK-SAME:  storageBytes 4
arc.model @UnionNested io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // Variant widths are computed recursively, so the larger struct variant of
  // two i16 fields determines the 4-byte size.
  arc.alloc_state : !arc.ref<!hw.union<x: !hw.struct<a: i16, b: i16>, y: i8>, state>
}

// A model without states requires no storage beyond its context.
// CHECK-LABEL: arc.model @HeaderOnly
// CHECK-SAME:  storageBytes 0
arc.model @HeaderOnly io !hw.modty<> {
  ^bb0(%arg0: !arc.context):
}

}

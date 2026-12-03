// RUN: circt-opt %s --arc-allocate-state=trace-taps=false | FileCheck %s --check-prefixes=CHECK,NOTAPS
// RUN: circt-opt %s --arc-allocate-state=trace-taps=true  | FileCheck %s --check-prefixes=CHECK,TAPS

// CHECK-LABEL: arc.model @test
// CHECK-SAME:  storageBytes 5781
// NOTAPS-NOT:  traceTaps
// TAPS-SAME:   traceTaps [#arc.trace_tap<i16, 5778, ["foo", "bar"]>, #arc.trace_tap<i1, 5780, ["baz"]>]
arc.model @test io !hw.modty<input x : i1, output y : i1> {
^bb0(%arg0: !arc.context):
  // CHECK-NEXT: ([[CTX:%.+]]: !arc.context):
  %0 = arc.alloc_state : !arc.state<i1>
  arc.alloc_state : !arc.state<i8>
  arc.alloc_state : !arc.state<i16>
  arc.alloc_state : !arc.state<i32>
  arc.alloc_state : !arc.state<i64>
  arc.alloc_state : !arc.state<i1> // make sure the current offset is not already 16-byte aligned
  arc.alloc_state : !arc.state<i9001>
  %1 = arc.alloc_state : !arc.state<i1>
  // CHECK-NEXT: arc.alloc_state {offset = 0 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 1 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 2 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 4 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 8 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 16 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 32 : i32}
  // CHECK-NEXT: arc.alloc_state {offset = 1158 : i32}
  arc.alloc_memory : !arc.memory<4 x i1, i1>
  arc.alloc_memory : !arc.memory<4 x i8, i1>
  arc.alloc_memory : !arc.memory<4 x i16, i1>
  arc.alloc_memory : !arc.memory<4 x i32, i1>
  arc.alloc_memory : !arc.memory<4 x i64, i1>
  arc.alloc_memory : !arc.memory<4 x i9001, i1>
  // CHECK-NEXT: arc.alloc_memory {offset = 1160 : i32, stride = 1 : i32} : !arc.memory<4 x i1, i1>
  // CHECK-NEXT: arc.alloc_memory {offset = 1164 : i32, stride = 1 : i32} : !arc.memory<4 x i8, i1>
  // CHECK-NEXT: arc.alloc_memory {offset = 1168 : i32, stride = 2 : i32} : !arc.memory<4 x i16, i1>
  // CHECK-NEXT: arc.alloc_memory {offset = 1184 : i32, stride = 4 : i32} : !arc.memory<4 x i32, i1>
  // CHECK-NEXT: arc.alloc_memory {offset = 1200 : i32, stride = 8 : i32} : !arc.memory<4 x i64, i1>
  // CHECK-NEXT: arc.alloc_memory {offset = 1232 : i32, stride = 1136 : i32} : !arc.memory<4 x i9001, i1>
  arc.root_input "x" : !arc.state<i1>
  arc.root_output "y" : !arc.state<i1>
  // CHECK-NEXT: arc.root_input "x" {offset = 5776 : i32}
  // CHECK-NEXT: arc.root_output "y" {offset = 5777 : i32}
  %2 = arc.alloc_state {names = ["foo", "bar"]} : !arc.state<i16>
  %3 = arc.alloc_state {name = "baz"} : !arc.state<i1>
  // CHECK-NEXT: arc.alloc_state {names = ["foo", "bar"], offset = 5778 : i32}
  // CHECK-NEXT: arc.alloc_state {name = "baz", offset = 5780 : i32}

  // Each use of a state gets a local accessor.
  // CHECK-NEXT: arc.initial {
  arc.initial {
    // CHECK-NEXT: scf.execute_region {
    scf.execute_region {
      // CHECK-NEXT: [[STATE:%.+]] = arc.context.state_offset [[CTX]][0] : !arc.state<i1>
      // CHECK-NEXT: arc.state_read [[STATE]] : <i1>
      arc.state_read %0 : <i1>
      // CHECK-NEXT: [[STATE:%.+]] = arc.context.state_offset [[CTX]][1158] : !arc.state<i1>
      // CHECK-NEXT: arc.state_read [[STATE]] : <i1>
      arc.state_read %1 : <i1>
      scf.yield
    }
  }

  // CHECK: arc.initial {
  arc.initial {
    %cstCAFE = hw.constant 0xCAFE: i16
    %cstTrue = hw.constant 1 : i1
    // CHECK: [[STATE:%.+]] = arc.context.state_offset [[CTX]][5778] : !arc.state<i16>
    // TAPS-NEXT:   arc.state_write [[STATE]] = %{{.+}} tap @test[0] : <i16>
    // NOTAPS-NEXT: arc.state_write [[STATE]] = %{{.+}} : <i16>
    arc.state_write %2 = %cstCAFE : !arc.state<i16>
    scf.execute_region {
      // CHECK: [[STATE:%.+]] = arc.context.state_offset [[CTX]][5780] : !arc.state<i1>
      // TAPS-NEXT:   arc.state_write [[STATE]] = %{{.+}} tap @test[1] : <i1>
      // NOTAPS-NEXT: arc.state_write [[STATE]] = %{{.+}} : <i1>
      arc.state_write %3 = %cstTrue : !arc.state<i1>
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
  arc.alloc_state : !arc.state<!hw.struct<tag: i5, sign_ext: i1, offset: i3, size: i2>>
}

// CHECK-LABEL: arc.model @ArrayPadding
// CHECK-SAME:  storageBytes 4
arc.model @ArrayPadding io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // This !hw.array is only 18 bits wide, but mapped to an !llvm.array, each
  // element gets aligned to the next power-of-two.
  arc.alloc_state : !arc.state<!hw.array<2xi9>>
}

// CHECK-LABEL: arc.model @UnionMaxVariant
// CHECK-SAME:  storageBytes 8
arc.model @UnionMaxVariant io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // A !hw.union is sized by its largest variant, not the sum of its variants,
  // so this allocates 8 bytes for the i64 rather than 9 for both fields.
  arc.alloc_state : !arc.state<!hw.union<small: i8, big: i64>>
}

// CHECK-LABEL: arc.model @UnionVariantPadding
// CHECK-SAME:  storageBytes 2
arc.model @UnionVariantPadding io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // Like struct fields and array elements, each variant is widened to a byte
  // and aligned to a power of two: the i9 maps to 16 bits, giving 2 bytes.
  arc.alloc_state : !arc.state<!hw.union<x: i9, y: i3>>
}

// CHECK-LABEL: arc.model @UnionOffset
// CHECK-SAME:  storageBytes 9
arc.model @UnionOffset io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // An explicit per-variant bit offset is honored when sizing the union: the
  // i8 sits at bit 64, requiring 9 bytes of storage.
  arc.alloc_state : !arc.state<!hw.union<x: i8 offset 64, y: i8>>
}

// CHECK-LABEL: arc.model @UnionNested
// CHECK-SAME:  storageBytes 4
arc.model @UnionNested io !hw.modty<> {
^bb0(%arg0: !arc.context):
  // Variant widths are computed recursively, so the larger struct variant of
  // two i16 fields determines the 4-byte size.
  arc.alloc_state : !arc.state<!hw.union<x: !hw.struct<a: i16, b: i16>, y: i8>>
}

// A model without states requires no storage beyond its context.
// CHECK-LABEL: arc.model @HeaderOnly
// CHECK-SAME:  storageBytes 0
arc.model @HeaderOnly io !hw.modty<> {
  ^bb0(%arg0: !arc.context):
}

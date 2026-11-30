// RUN: circt-opt %s --split-input-file --verify-diagnostics

// expected-error @below {{referenced type must be storable in memory}}
func.func @UnstorableRef(%arg0: !arc.ref<index, local>)

// -----

func.func @SliceTooLong(%arg0: !arc.ref<!hw.array<2xi32>, local>, %arg1: index) {
  // expected-error @below {{result cannot have more elements than input}}
  %0 = arc.ref.array_slice %arg0[%arg1] : !arc.ref<!hw.array<2xi32>, local> -> !arc.ref<!hw.array<3xi32>, local>
  return
}

// -----

func.func @SliceElementMismatch(%arg0: !arc.ref<!hw.array<2xi32>, local>, %arg1: index) {
  // expected-error @below {{element types of input and result must match}}
  %0 = arc.ref.array_slice %arg0[%arg1] : !arc.ref<!hw.array<2xi32>, local> -> !arc.ref<!hw.array<1xi16>, local>
  return
}

// -----

// expected-error @below {{expected array constant with 2 elements}}
arc.ref.global @WrongArraySize : !hw.array<2xi32> = [1 : i32]

// -----

// expected-error @below {{expected integer constant of type 'i32'}}
arc.ref.global @WrongIntType : !hw.array<2xi32> = [1 : i32, 2 : i16]

// -----

// expected-error @below {{expected struct constant with 2 fields}}
arc.ref.global @WrongStructSize : !hw.struct<a: i1, b: i2> = [true]

// -----

arc.ref.global @Const : !hw.array<2xi32> = [1 : i32, 2 : i32]
func.func @GlobalTypeMismatch() {
  // expected-error @below {{result type '!arc.ref<!hw.array<2xi16>, readonly>' does not match type '!hw.array<2xi32>' of global 'Const'}}
  %0 = arc.ref.get_global @Const : !arc.ref<!hw.array<2xi16>, readonly>
  return
}

// -----

func.func @UnknownGlobal() {
  // expected-error @below {{'Unknown' does not reference a valid `arc.ref.global`}}
  %0 = arc.ref.get_global @Unknown : !arc.ref<!hw.array<2xi16>, readonly>
  return
}

// -----

func.func @AllocNotLocal() {
  // expected-error @below {{must produce a `local` reference}}
  %0 = arc.ref.alloc : !arc.ref<i32, state>
  return
}

// -----

func.func @DeallocNotAlloc(%arg0: !arc.ref<i32, local>) {
  // expected-error @below {{operand must be defined by an `arc.ref.alloc`}}
  arc.ref.dealloc %arg0 : !arc.ref<i32, local>
  return
}

// -----

func.func @ZeroReadonly(%arg0: !arc.ref<i32, readonly>) {
  // expected-error @below {{cannot write through a readonly reference}}
  arc.ref.zero %arg0 : !arc.ref<i32, readonly>
  return
}

// -----

func.func @StoreToReadonly(%arg0: !arc.ref<i32, readonly>, %arg1: i32) {
  // expected-error @below {{cannot write through a readonly reference}}
  arc.ref.store %arg1, %arg0 : !arc.ref<i32, readonly>
  return
}

// -----

func.func @CopyToReadonly(%arg0: !arc.ref<i32, readonly>, %arg1: !arc.ref<i32, local>) {
  // expected-error @below {{cannot write through a readonly reference}}
  arc.ref.copy %arg0, %arg1 : !arc.ref<i32, readonly>, !arc.ref<i32, local>
  return
}

// -----

func.func @CastLocalToState(%arg0: !arc.ref<i32, local>) {
  // expected-error @below {{cannot cast between `local` and state references}}
  %0 = arc.ref.kind_cast %arg0 : !arc.ref<i32, local> to !arc.ref<i32, state>
  return
}

// -----

func.func @CastReadonlyToWritable(%arg0: !arc.ref<i32, readonly>) {
  // expected-error @below {{cannot make an immutable reference writable}}
  %0 = arc.ref.kind_cast %arg0 : !arc.ref<i32, readonly> to !arc.ref<i32, local>
  return
}

// -----

func.func @FieldMissing(%arg0: !arc.ref<!hw.struct<a: i8>, local>) {
  // expected-error @below {{has no field 'b'}}
  %0 = arc.ref.field %arg0["b"] : !arc.ref<!hw.struct<a: i8>, local>
  return
}

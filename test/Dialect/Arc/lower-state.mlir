// RUN: circt-opt %s --arc-lower-state | FileCheck %s

func.func private @VoidFunc()
func.func private @RandomI42() -> i42
func.func private @ConsumeI42(i42)
func.func private @ConsumeI64(i64)
func.func private @IdI42(i42) -> i42

arc.define @Not(%arg0: !seq.clock) -> !seq.clock {
  %0 = seq.clock_inv %arg0
  arc.output %0 : !seq.clock
}

arc.define @IdI42Arc(%arg0: i42) -> i42 {
  arc.output %arg0 : i42
}

arc.define @IdI64Arc(%arg0: i64) -> i64 {
  arc.output %arg0 : i64
}

arc.define @IdI2AndI42Arc(%arg0: i2, %arg1: i42) -> (i2, i42) {
  arc.output %arg0, %arg1 : i2, i42
}

arc.define @IdI2AndI42AndI1Arc(%arg0: i2, %arg1: i42, %arg2: i1) -> (i2, i42, i1) {
  arc.output %arg0, %arg1, %arg2 : i2, i42, i1
}

arc.define @IdI2AndI42AndI1AndI42Arc(%arg0: i2, %arg1: i42, %arg2: i1, %arg3: i42) -> (i2, i42, i1, i42) {
  arc.output %arg0, %arg1, %arg2, %arg3 : i2, i42, i1, i42
}

arc.define @RandomI42Arc() -> i42 {
  %0 = hw.constant 42 : i42
  arc.output %0 : i42
}

arc.define @RandomI42AndI19Arc() -> (i42, i19) {
  %0 = hw.constant 42 : i42
  %1 = hw.constant 1337 : i19
  arc.output %0, %1 : i42, i19
}

// CHECK-LABEL: arc.model @Empty
// CHECK-NEXT:  ^bb0(%arg0: !arc.context):
// CHECK-NEXT:    [[NWK:%.+]] = hw.constant -1 : i64
// CHECK-NEXT:    arc.set_next_wakeup %arg0, [[NWK]]
// CHECK-NEXT:  }
hw.module @Empty() {}

// CHECK-LABEL: arc.model @InputToOutput
hw.module @InputToOutput(in %a: i42, out b: i42) {
  // CHECK:      [[TMP1:%.+]] = arc.ref.load %in_a
  // CHECK-NEXT: [[TMP2:%.+]] = comb.xor [[TMP1]]
  // CHECK-NEXT: [[TMP3:%.+]] = func.call @IdI42([[TMP2]])
  %2 = comb.xor %1 : i42
  %1 = func.call @IdI42(%0) : (i42) -> i42
  %0 = comb.xor %a : i42
  // CHECK-NEXT: func.call @ConsumeI42([[TMP2]])
  func.call @ConsumeI42(%0) : (i42) -> ()
  // CHECK-NEXT: [[TMP4:%.+]] = comb.xor [[TMP3]]
  // CHECK-NEXT: arc.ref.store [[TMP4]], %out_b
  hw.output %2 : i42
}

// CHECK-LABEL: arc.model @ReadsBeforeUpdate
hw.module @ReadsBeforeUpdate(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q1:%.+]] = arc.alloc_state {name = "q1"}
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // CHECK:      scf.if {{%.+}} {
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.ref.load [[Q0]]
  // CHECK-NEXT:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK-NEXT:   arc.ref.store [[TMP2]], [[Q1]]
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.ref.load %in_a
  // CHECK-NEXT:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK-NEXT:   arc.ref.store [[TMP2]], [[Q0]]
  // CHECK-NEXT: }
  %q1 = arc.state @IdI42Arc(%q0) clock %clock latency 1 {names = ["q1"]} : (i42) -> i42
  %q0 = arc.state @IdI42Arc(%a) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK-NEXT: [[TMP:%.+]] = arc.ref.load [[Q1]]
  // CHECK-NEXT: arc.ref.store [[TMP]], %out_b
  hw.output %q1 : i42
}

// CHECK-LABEL: arc.model @ReadsAfterUpdate
hw.module @ReadsAfterUpdate(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state {name = "q1"}
  // CHECK: [[Q0_OLD:%.+]] = arc.ref.load [[Q0]]
  // CHECK:      scf.if {{%.+}} {
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.ref.load %in_a
  // CHECK-NEXT:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK-NEXT:   arc.ref.store [[TMP2]], [[Q0]]
  // CHECK-NEXT:   [[TMP:%.+]] = arc.call @IdI42Arc([[Q0_OLD]])
  // CHECK-NEXT:   arc.ref.store [[TMP]], [[Q1]]
  // CHECK-NEXT: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock latency 1 {names = ["q1"]} : (i42) -> i42
  // CHECK-NEXT: [[TMP:%.+]] = arc.ref.load [[Q1]]
  // CHECK-NEXT: arc.ref.store [[TMP]], %out_b
  hw.output %q1 : i42
}

// CHECK-LABEL: arc.model @ClockDivBy4
hw.module @ClockDivBy4(in %clock: !seq.clock, out z: !seq.clock) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state {name = "q1"}
  // CHECK: [[TMP1:%.+]] = arc.ref.load %in_clock
  // CHECK: [[TMP2:%.+]] = seq.from_clock [[TMP1]]
  // CHECK: [[CLOCK_EDGE:%.+]] = comb.and {{%.+}}, [[TMP2]]
  // CHECK: scf.if [[CLOCK_EDGE]] {
  // CHECK:   arc.ref.store {{%.+}}, [[Q0]]
  // CHECK: }
  %q0 = arc.state @Not(%q0) clock %clock latency 1 {names = ["q0"]} : (!seq.clock) -> !seq.clock
  // CHECK: [[TMP1:%.+]] = arc.ref.load [[Q0]]
  // CHECK: [[TMP2:%.+]] = seq.from_clock [[TMP1]]
  // CHECK: [[Q0_EDGE:%.+]] = comb.and {{%.+}}, [[TMP2]]
  // CHECK: scf.if [[Q0_EDGE]] {
  // CHECK:   arc.ref.store {{%.+}}, [[Q1]]
  // CHECK: }
  %q1 = arc.state @Not(%q1) clock %q0 latency 1 {names = ["q1"]} : (!seq.clock) -> !seq.clock
  // CHECK: [[Q1_NEW:%.+]] = arc.ref.load [[Q1]]
  // CHECK: arc.ref.store [[Q1_NEW]], %out_z
  hw.output %q1 : !seq.clock
}

// CHECK-LABEL: arc.model @EnablePort
hw.module @EnablePort(in %clock: !seq.clock, in %a: i42, in %en: i1) {
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[EN:%.+]] = arc.ref.load %in_en
  // CHECK:   scf.if [[EN]] {
  // CHECK:     arc.ref.store
  // CHECK:     arc.ref.store
  // CHECK:   }
  // CHECK: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock enable %en latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock enable %en latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @EnableLocal
hw.module @EnableLocal(in %clock: !seq.clock, in %a: i42) {
  // CHECK: [[TMP1:%.+]] = hw.constant 9001
  // CHECK: [[TMP2:%.+]] = arc.ref.load %in_a
  // CHECK: [[TMP3:%.+]] = comb.icmp ne [[TMP2]], [[TMP1]]
  // CHECK: scf.if {{%.+}} {
  // CHECK:   scf.if [[TMP3]] {
  // CHECK:     arc.ref.store
  // CHECK:     arc.ref.store
  // CHECK:   }
  // CHECK: }
  %0 = hw.constant 9001 : i42
  %1 = comb.icmp ne %a, %0 : i42
  %q0 = arc.state @IdI42Arc(%a) clock %clock enable %1 latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock enable %1 latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @Reset
hw.module @Reset(in %clock: !seq.clock, in %a: i42, in %reset: i1) {
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[RESET:%.+]] = arc.ref.load %in_reset
  // CHECK:   scf.if [[RESET]] {
  // CHECK:     arc.ref.store
  // CHECK:     arc.ref.store
  // CHECK:   }
  // CHECK: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock reset %reset latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock reset %reset latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @ResetLocal
hw.module @ResetLocal(in %clock: !seq.clock, in %a: i42) {
  // CHECK: [[TMP1:%.+]] = hw.constant 9001
  // CHECK: [[TMP2:%.+]] = arc.ref.load %in_a
  // CHECK: [[TMP3:%.+]] = comb.icmp ne [[TMP2]], [[TMP1]]
  // CHECK: scf.if {{%.+}} {
  // CHECK:   scf.if [[TMP3]] {
  // CHECK:     arc.ref.store
  // CHECK:     arc.ref.store
  // CHECK:   }
  // CHECK: }
  %0 = hw.constant 9001 : i42
  %1 = comb.icmp ne %a, %0 : i42
  %q0 = arc.state @IdI42Arc(%a) clock %clock reset %1 latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock reset %1 latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @ResetAndEnable
hw.module @ResetAndEnable(in %clock: !seq.clock, in %a: i42, in %reset: i1, in %en: i1) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state {name = "q1"}
  // CHECK: [[Q2:%.+]] = arc.alloc_state {name = "q2"}
  // CHECK: [[Q3:%.+]] = arc.alloc_state {name = "q3"}
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[EN:%.+]] = arc.ref.load %in_en
  // CHECK:   scf.if [[EN]] {
  // CHECK:     arc.ref.store {{%.+}}, [[Q0]]
  // CHECK:   }
  // CHECK:   [[RESET:%.+]] = arc.ref.load %in_reset
  // CHECK:   scf.if [[RESET]] {
  // CHECK:     [[TMP:%.+]] = hw.constant 0
  // CHECK:     arc.ref.store [[TMP]], [[Q1]]
  // CHECK:     [[TMP:%.+]] = hw.constant 0
  // CHECK:     arc.ref.store [[TMP]], [[Q2]]
  // CHECK:     [[TMP:%.+]] = hw.constant 0
  // CHECK:     arc.ref.store [[TMP]], [[Q3]]
  // CHECK:   } else {
  // CHECK:     [[EN:%.+]] = arc.ref.load %in_en
  // CHECK:     scf.if [[EN]] {
  // CHECK:       arc.ref.store {{%.+}}, [[Q1]]
  // CHECK:       arc.ref.store {{%.+}}, [[Q2]]
  // CHECK:     }
  // CHECK:     arc.ref.store {{%.+}}, [[Q3]]
  // CHECK:   }
  // CHECK: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock enable %en latency 1 {names = ["q0"]} : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock enable %en reset %reset latency 1 {names = ["q1"]} : (i42) -> i42
  %q2 = arc.state @IdI42Arc(%q1) clock %clock enable %en reset %reset latency 1 {names = ["q2"]} : (i42) -> i42
  %q3 = arc.state @IdI42Arc(%q2) clock %clock reset %reset latency 1 {names = ["q3"]} : (i42) -> i42
}

// CHECK-LABEL: arc.model @BlackBox
hw.module @BlackBox(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // CHECK: [[S:%.+]] = arc.alloc_state {name = "ext/s"}
  // CHECK: [[P:%.+]] = arc.alloc_state {name = "ext/p"}
  // CHECK: [[Q:%.+]] = arc.alloc_state {name = "ext/q"}
  // CHECK: [[R:%.+]] = arc.alloc_state {name = "ext/r"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state {name = "q1"}
  // CHECK: scf.if {{%.+}} {
  // CHECK:   arc.ref.store {{%.+}}, [[Q0]]
  // CHECK: }
  %0 = arc.state @IdI42Arc(%a) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK: [[Q0_NEW:%.+]] = arc.ref.load [[Q0]]
  // CHECK: [[S_NEW:%.+]] = arc.ref.load [[S]]
  // CHECK: [[TMP:%.+]] = comb.and [[Q0_NEW]], [[S_NEW]]
  // CHECK: [[Q0_NEW:%.+]] = arc.ref.load [[Q0]]
  // CHECK: arc.ref.store [[Q0_NEW]], [[P]]
  // CHECK: arc.ref.store [[TMP]], [[Q]]
  %1 = comb.and %0, %3 : i42
  %2, %3 = hw.instance "ext" @BlackBoxExt(p: %0: i42, q: %1: i42) -> (r: i42, s: i42)
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[S_NEW:%.+]] = arc.ref.load [[S]]
  // CHECK:   [[TMP:%.+]] = arc.call @IdI42Arc([[S_NEW]])
  // CHECK:   arc.ref.store [[TMP]], [[Q1]]
  // CHECK: }
  %4 = arc.state @IdI42Arc(%3) clock %clock latency 1 {names = ["q1"]} : (i42) -> i42
  // CHECK: [[R_NEW:%.+]] = arc.ref.load [[R]]
  // CHECK: [[Q1_NEW:%.+]] = arc.ref.load [[Q1]]
  // CHECK: [[TMP:%.+]] = comb.or [[R_NEW]], [[Q1_NEW]]
  // CHECK: arc.ref.store [[TMP]], %out_b
  %5 = comb.or %2, %4 : i42
  hw.output %5 : i42
}

hw.module.extern private @BlackBoxExt(in %p: i42, in %q: i42, out r: i42, out s: i42)

// CHECK-LABEL: arc.model @MemoryInputToOutput
hw.module @MemoryInputToOutput(in %clock: !seq.clock, in %a: i2, in %b: i42, out c: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_state {memory}
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.ref.load %in_a
  // CHECK:   [[B:%.+]] = arc.ref.load %in_b
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI2AndI42Arc([[A]], [[B]])
  // CHECK:   [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK-NEXT:   arc.ref.store [[TMP]]#1, [[ELEM]]
  // CHECK: }
  %mem = arc.memory <4 x i42, i2>
  %0 = arc.memory_read_port %mem[%a] : <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42Arc(%a, %b) clock %clock latency 1 : <4 x i42, i2>, i2, i42
  // CHECK: [[A:%.+]] = arc.ref.load %in_a
  // CHECK: [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK-NEXT: [[TMP:%.+]] = arc.ref.load [[ELEM]]
  // CHECK: arc.ref.store [[TMP]], %out_c
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @MemoryReadBeforeUpdate
hw.module @MemoryReadBeforeUpdate(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1, out c: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // CHECK: [[MEM:%.+]] = arc.alloc_state {memory}
  // Port ops are ignored. Writes are lowered with `arc.memory`, reads when they
  // are used by an op.
  %0 = arc.memory_read_port %mem[%a] : <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42Arc(%a, %b) clock %clock latency 1 : <4 x i42, i2>, i2, i42
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.ref.load %in_a
  // CHECK:   [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.ref.load [[ELEM]]
  // CHECK:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK:   arc.ref.store [[TMP2]], [[Q0]]
  %q0 = arc.state @IdI42Arc(%0) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK:   [[A:%.+]] = arc.ref.load %in_a
  // CHECK:   [[B:%.+]] = arc.ref.load %in_b
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI2AndI42Arc([[A]], [[B]])
  // CHECK:   [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK-NEXT:   arc.ref.store [[TMP]]#1, [[ELEM]]
  %mem = arc.memory <4 x i42, i2>
  // CHECK: }
  // CHECK: [[Q0_NEW:%.+]] = arc.ref.load [[Q0]]
  // CHECK: arc.ref.store [[Q0_NEW]], %out_c
  hw.output %q0 : i42
}

// CHECK-LABEL: arc.model @MemoryReadAfterUpdate
hw.module @MemoryReadAfterUpdate(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1, out c: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_state {memory}
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // Port ops are ignored. Writes are lowered with `arc.memory`, reads when they
  // are used by an op.
  %0 = arc.memory_read_port %mem[%a] : <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42Arc(%a, %b) clock %clock latency 1 : <4 x i42, i2>, i2, i42
  // CHECK: [[A:%.+]] = arc.ref.load %in_a
  // CHECK: [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK-NEXT: [[READ_OLD:%.+]] = arc.ref.load [[ELEM]]
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.ref.load %in_a
  // CHECK:   [[B:%.+]] = arc.ref.load %in_b
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI2AndI42Arc([[A]], [[B]])
  // CHECK:   [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK-NEXT:   arc.ref.store [[TMP]]#1, [[ELEM]]
  %mem = arc.memory <4 x i42, i2>
  // CHECK:   [[TMP:%.+]] = arc.call @IdI42Arc([[READ_OLD]])
  // CHECK:   arc.ref.store [[TMP]], [[Q0]]
  %q0 = arc.state @IdI42Arc(%0) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK: }
  // CHECK: [[Q0_NEW:%.+]] = arc.ref.load [[Q0]]
  // CHECK: arc.ref.store [[Q0_NEW]], %out_c
  hw.output %q0 : i42
}

// CHECK-LABEL: arc.model @MemoryEnable
hw.module @MemoryEnable(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1) {
  // CHECK: [[MEM:%.+]] = arc.alloc_state {memory}
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.ref.load %in_a
  // CHECK:   [[B:%.+]] = arc.ref.load %in_b
  // CHECK:   [[EN:%.+]] = arc.ref.load %in_en
  // CHECK:   [[TMP:%.+]]:3 = arc.call @IdI2AndI42AndI1Arc([[A]], [[B]], [[EN]])
  // CHECK:   scf.if [[TMP]]#2 {
  // CHECK:     [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK-NEXT:     arc.ref.store [[TMP]]#1, [[ELEM]]
  // CHECK:   }
  // CHECK: }
  %mem = arc.memory <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42AndI1Arc(%a, %b, %en) clock %clock enable latency 1 : <4 x i42, i2>, i2, i42, i1
}

// CHECK-LABEL: arc.model @MemoryEnableAndMask
hw.module @MemoryEnableAndMask(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1, in %mask: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_state {memory}
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.ref.load %in_a
  // CHECK:   [[B:%.+]] = arc.ref.load %in_b
  // CHECK:   [[EN:%.+]] = arc.ref.load %in_en
  // CHECK:   [[MASK:%.+]] = arc.ref.load %in_mask
  // CHECK:   [[TMP:%.+]]:4 = arc.call @IdI2AndI42AndI1AndI42Arc([[A]], [[B]], [[EN]], [[MASK]])
  // CHECK:   scf.if [[TMP]]#2 {
  // CHECK:     [[ALL_ONES:%.+]] = hw.constant -1
  // CHECK:     [[MASK_INV:%.+]] = comb.xor bin [[TMP]]#3, [[ALL_ONES]]
  // CHECK:     [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK-NEXT:     [[DATA_OLD:%.+]] = arc.ref.load [[ELEM]]
  // CHECK:     [[MASKED_OLD:%.+]] = comb.and bin [[MASK_INV]], [[DATA_OLD]]
  // CHECK:     [[MASKED_NEW:%.+]] = comb.and bin [[TMP]]#3, [[TMP]]#1
  // CHECK:     [[DATA_NEW:%.+]] = comb.or bin [[MASKED_OLD]], [[MASKED_NEW]]
  // CHECK:     [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK-NEXT:     arc.ref.store [[DATA_NEW]], [[ELEM]]
  // CHECK:   }
  // CHECK: }
  %mem = arc.memory <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42AndI1AndI42Arc(%a, %b, %en, %mask) clock %clock enable mask latency 1 : <4 x i42, i2>, i2, i42, i1, i42
}

// CHECK-LABEL: arc.model @SimpleInitial
hw.module @SimpleInitial() {
  // CHECK: arc.initial {
  // CHECK:   func.call @VoidFunc() {initA}
  // CHECK:   func.call @VoidFunc() {initB}
  // CHECK: }
  // CHECK: func.call @VoidFunc() {body}
  seq.initial() {
    func.call @VoidFunc() {initA} : () -> ()
  } : () -> ()
  func.call @VoidFunc() {body} : () -> ()
  seq.initial() {
    func.call @VoidFunc() {initB} : () -> ()
  } : () -> ()
}

// CHECK-LABEL: arc.model @InitialWithDependencies
hw.module @InitialWithDependencies() {
  // CHECK:      arc.initial {
  // CHECK-NEXT:   func.call @VoidFunc() {before}
  // CHECK-NEXT:   [[A:%.+]] = func.call @RandomI42() {initA}
  // CHECK-NEXT:   [[B:%.+]] = func.call @RandomI42() {initB}
  // CHECK-NEXT:   [[TMP:%.+]] = comb.add [[A]], [[B]]
  // CHECK-NEXT:   func.call @ConsumeI42([[TMP]])
  // CHECK-NEXT:   func.call @VoidFunc() {after}
  // CHECK-NEXT: }

  seq.initial() {
    func.call @VoidFunc() {before} : () -> ()
  } : () -> ()

  // This pulls up %initA, %initB, %initC since it depends on their SSA values.
  seq.initial(%initC) {
  ^bb0(%arg0: i42):
    func.call @ConsumeI42(%arg0) : (i42) -> ()
  } : (!seq.immutable<i42>) -> ()

  seq.initial() {
    func.call @VoidFunc() {after} : () -> ()
  } : () -> ()

  // The following is pulled up.
  %initA = seq.initial() {
    %1 = func.call @RandomI42() {initA} : () -> i42
    seq.yield %1 : i42
  } : () -> (!seq.immutable<i42>)

  %initB = seq.initial() {
    %2 = func.call @RandomI42() {initB} : () -> i42
    seq.yield %2 : i42
  } : () -> (!seq.immutable<i42>)

  %initC = seq.initial(%initA, %initB) {
  ^bb0(%arg0: i42, %arg1: i42):
    %3 = comb.add %arg0, %arg1 : i42
    seq.yield %3 : i42
  } : (!seq.immutable<i42>, !seq.immutable<i42>) -> (!seq.immutable<i42>)
}

// CHECK-LABEL: arc.model @FromImmutableCast
hw.module @FromImmutableCast() {
  // CHECK: [[STORAGE:%.+]] = arc.alloc_state
  // CHECK: arc.initial {
  // CHECK:   [[TMP:%.+]] = func.call @RandomI42()
  // CHECK:   arc.ref.store [[TMP]], [[STORAGE]]
  // CHECK: }
  // CHECK: [[TMP:%.+]] = arc.ref.load [[STORAGE]]
  // CHECK: func.call @ConsumeI42([[TMP]])
  func.call @ConsumeI42(%1) : (i42) -> ()
  %1 = seq.from_immutable %0 : (!seq.immutable<i42>) -> i42
  %0 = seq.initial() {
    %2 = func.call @RandomI42() : () -> (i42)
    seq.yield %2 : i42
  } : () -> (!seq.immutable<i42>)
}

// CHECK-LABEL: arc.model @Taps
hw.module @Taps() {
  // CHECK: [[STORAGE:%.+]] = arc.alloc_state
  // CHECK: [[TMP:%.+]] = func.call @RandomI42()
  // CHECK: arc.ref.store [[TMP]], [[STORAGE]]
  %0 = func.call @RandomI42() : () -> i42
  arc.tap %0 {names = ["myTap"]} : i42
}

// CHECK-LABEL: arc.model @StateInitializerUsesOtherState
hw.module @StateInitializerUsesOtherState(in %clock: !seq.clock, in %a: i42, in %b: i19) {
  // CHECK: [[Q2:%.+]] = arc.alloc_state {name = "q2"}
  // CHECK: [[Q3:%.+]] = arc.alloc_state {name = "q3"}
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state {name = "q1"}
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[A:%.+]] = arc.ref.load %in_a
  // CHECK-NEXT:   arc.ref.store [[A]], [[Q0]]
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.ref.load [[Q0]]
  // CHECK-NEXT:   [[TMP2:%.+]] = comb.xor [[TMP1]]
  // CHECK-NEXT:   arc.ref.store [[TMP2]], [[Q1]]
  // CHECK-NEXT:   [[TMP:%.+]] = arc.ref.load [[Q1]]
  // CHECK-NEXT:   arc.ref.store [[TMP]], [[Q2]]
  // CHECK-NEXT:   [[TMP:%.+]] = arc.ref.load %in_b
  // CHECK-NEXT:   arc.ref.store [[TMP]], [[Q3]]
  // CHECK-NEXT: }
  arc.state @RandomI42AndI19Arc() clock %clock initial (%2, %b : i42, i19) latency 1 {names = ["q2", "q3"]} : () -> (i42, i19)
  %2 = arc.state @RandomI42Arc() clock %clock initial (%1 : i42) latency 1 {names = ["q1"]} : () -> i42
  %1 = comb.xor %0 : i42
  %0 = arc.state @RandomI42Arc() clock %clock initial (%a : i42) latency 1 {names = ["q0"]} : () -> i42
}

// CHECK-LABEL: arc.model @StateInitializerUsesInitial
hw.module @StateInitializerUsesInitial(in %clock: !seq.clock) {
  // CHECK:      [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[TMP1:%.+]] = hw.constant 9001
  // CHECK-NEXT:   [[TMP2:%.+]] = comb.xor [[TMP1]]
  // CHECK-NEXT:   arc.ref.store [[TMP2]], [[Q0]]
  // CHECK-NEXT: }
  %0 = seq.initial() {
    %4 = hw.constant 9001 : i42
    seq.yield %4 : i42
  } : () -> !seq.immutable<i42>
  %1 = seq.initial(%0) {
  ^bb0(%5: i42):
    %6 = comb.xor %5 : i42
    seq.yield %6 : i42
  } : (!seq.immutable<i42>) -> !seq.immutable<i42>
  %2 = seq.from_immutable %1 : (!seq.immutable<i42>) -> i42
  %3 = arc.state @RandomI42Arc() clock %clock initial (%2 : i42) latency 1 {names = ["q0"]} : () -> i42
}

// CHECK-LABEL: arc.model @SimpleFinal
hw.module @SimpleFinal() {
  // CHECK:      arc.final {
  // CHECK-NEXT:   func.call @VoidFunc() {finalA}
  // CHECK-NEXT:   func.call @VoidFunc() {finalB}
  // CHECK-NEXT: }
  // CHECK-NEXT: func.call @VoidFunc() {body}
  llhd.final {
    func.call @VoidFunc() {finalA} : () -> ()
    llhd.halt
  }
  func.call @VoidFunc() {body} : () -> ()
  llhd.final {
    func.call @VoidFunc() {finalB} : () -> ()
    llhd.halt
  }
}

// CHECK-LABEL: arc.model @FinalWithDependencies
hw.module @FinalWithDependencies() {
  // CHECK:      arc.final {
  // CHECK-NEXT:   [[TMP:%.+]] = hw.constant 9001
  // CHECK-NEXT:   func.call @ConsumeI42([[TMP]]) {finalA}
  // CHECK-NEXT:   [[TMP:%.+]] = func.call @RandomI42() {sideEffect}
  // CHECK-NEXT:   func.call @ConsumeI42([[TMP]]) {finalB}
  // CHECK-NEXT: }
  // CHECK-NEXT: func.call @VoidFunc() {body}
  // CHECK-NEXT: func.call @RandomI42() {sideEffect}
  llhd.final {
    func.call @ConsumeI42(%0) {finalA} : (i42) -> ()
    llhd.halt
  }
  func.call @VoidFunc() {body} : () -> ()
  llhd.final {
    func.call @ConsumeI42(%1) {finalB} : (i42) -> ()
    llhd.halt
  }
  %0 = hw.constant 9001 : i42
  %1 = func.call @RandomI42() {sideEffect} : () -> i42
}

// CHECK-LABEL: arc.model @FinalWithControlFlow
hw.module @FinalWithControlFlow() {
  // CHECK:      arc.final {
  // CHECK-NEXT:   scf.execute_region {
  // CHECK-NEXT:     [[TMP:%.+]] = func.call @RandomI42()
  // CHECK-NEXT:     cf.br ^[[BB:.+]]([[TMP]] : i42)
  // CHECK-NEXT:   ^[[BB]]([[TMP:%.+]]: i42)
  // CHECK-NEXT:     func.call @ConsumeI42([[TMP]])
  // CHECK-NEXT:     scf.yield
  // CHECK-NEXT:   }
  // CHECK-NEXT: }
  llhd.final {
    %0 = func.call @RandomI42() : () -> i42
    cf.br ^bb0(%0 : i42)
  ^bb0(%1: i42):
    func.call @ConsumeI42(%1) : (i42) -> ()
    llhd.halt
  }
}

// CHECK-LABEL: arc.model @UnclockedDpiCall
hw.module @UnclockedDpiCall(in %a: i42, out b: i42) {
  // CHECK: [[TMP1:%.+]] = arc.ref.load %in_a
  // CHECK: [[TMP2:%.+]] = func.call @IdI42([[TMP1]])
  %0 = sim.func.dpi.call @IdI42(%a) : (i42) -> i42
  // CHECK: arc.ref.store [[TMP2]], %out_b
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @ClockedDpiCall
hw.module @ClockedDpiCall(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state {name = "q1"}
  // CHECK: [[Q0_OLD:%.+]] = arc.ref.load [[Q0]]
  // CHECK:      scf.if {{%.+}} {
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.ref.load %in_a
  // CHECK-NEXT:   [[TMP2:%.+]] = func.call @IdI42([[TMP1]])
  // CHECK-NEXT:   arc.ref.store [[TMP2]], [[Q0]]
  // CHECK-NEXT:   [[TMP3:%.+]] = func.call @IdI42([[Q0_OLD]])
  // CHECK-NEXT:   arc.ref.store [[TMP3]], [[Q1]]
  // CHECK-NEXT: }
  %0 = sim.func.dpi.call @IdI42(%a) clock %clock {names = ["q0"]} : (i42) -> i42
  %1 = sim.func.dpi.call @IdI42(%0) clock %clock {names = ["q1"]} : (i42) -> i42
  // CHECK-NEXT: [[TMP:%.+]] = arc.ref.load [[Q1]]
  // CHECK-NEXT: arc.ref.store [[TMP]], %out_b
  hw.output %1 : i42
}

// CHECK-LABEL: arc.model @OpsWithRegions
hw.module @OpsWithRegions(in %clock: !seq.clock, in %a: i42, in %b: i1, out c: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state {name = "q0"}
  %0 = scf.if %b -> (i42) {
    scf.yield %a : i42
  } else {
    scf.yield %1 : i42
  }
  // CHECK: [[A:%.+]] = arc.ref.load %in_a
  // CHECK: [[Q0_OLD:%.+]] = arc.ref.load [[Q0]]
  // CHECK: [[B:%.+]] = arc.ref.load %in_b
  // CHECK: [[IF_OLD:%.+]] = scf.if [[B]] -> (i42) {
  // CHECK:   scf.yield [[A]]
  // CHECK: } else {
  // CHECK:   scf.yield [[Q0_OLD]]
  // CHECK: }
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[TMP:%.+]] = arc.call @IdI42Arc([[IF_OLD]])
  // CHECK:   arc.ref.store [[TMP]], [[Q0]]
  // CHECK: }
  %1 = arc.state @IdI42Arc(%0) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK: [[A:%.+]] = arc.ref.load %in_a
  // CHECK: [[Q0_NEW:%.+]] = arc.ref.load [[Q0]]
  // CHECK: [[B:%.+]] = arc.ref.load %in_b
  // CHECK: [[IF_NEW:%.+]] = scf.if [[B]] -> (i42) {
  // CHECK:   scf.yield [[A]]
  // CHECK: } else {
  // CHECK:   scf.yield [[Q0_NEW]]
  // CHECK: }
  // CHECK: arc.ref.store [[IF_NEW]], %out_c
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @Triggered
hw.module @Triggered(in %clock: i1, in %a: i42) {
  // CHECK: [[IN_CLOCK:%.+]] = arc.root_input "clock"
  // CHECK: [[IN_A:%.+]] = arc.root_input "a"
  // CHECK: [[A:%.+]] = arc.ref.load [[IN_A]]
  // CHECK: [[CLOCK:%.+]] = arc.ref.load [[IN_CLOCK]]
  // CHECK: [[OLD_CLOCK:%.+]] = arc.ref.load
  // CHECK: arc.ref.store
  // CHECK: [[EDGE:%.+]] = comb.xor [[OLD_CLOCK]], [[CLOCK]]
  // CHECK: [[POSEDGE:%.+]] = comb.and [[EDGE]], [[CLOCK]]
  // CHECK: scf.if [[POSEDGE]] {
  // CHECK:   func.call @ConsumeI42([[A]])
  // CHECK: }
  hw.triggered posedge %clock(%a) : i42 {
  ^bb0(%arg: i42):
    func.call @ConsumeI42(%arg) : (i42) -> ()
  }
}

// CHECK-LABEL: arc.model @TriggeredCurrentTime
hw.module @TriggeredCurrentTime(in %clock: i1) {
  // CHECK: [[IN_CLOCK:%.+]] = arc.root_input "clock"
  // CHECK: [[CLOCK:%.+]] = arc.ref.load [[IN_CLOCK]]
  // CHECK: [[OLD_CLOCK:%.+]] = arc.ref.load
  // CHECK: arc.ref.store
  // CHECK: [[EDGE:%.+]] = comb.xor [[OLD_CLOCK]], [[CLOCK]]
  // CHECK: [[POSEDGE:%.+]] = comb.and [[EDGE]], [[CLOCK]]
  // CHECK: scf.if [[POSEDGE]] {
  // CHECK:   [[TIME_INT:%.+]] = arc.current_time %arg0
  // CHECK:   [[TIME:%.+]] = llhd.int_to_time [[TIME_INT]]
  // CHECK:   [[TIME_AS_INT:%.+]] = llhd.time_to_int [[TIME]]
  // CHECK:   func.call @ConsumeI64([[TIME_AS_INT]])
  // CHECK: }
  // CHECK-NOT: llhd.current_time
  hw.triggered posedge %clock {
    %0 = llhd.current_time
    %1 = llhd.time_to_int %0
    func.call @ConsumeI64(%1) : (i64) -> ()
  }
}

// Regression check on worklist producing false positive comb loop errors.
// CHECK-LABEL: @CombLoopRegression
hw.module @CombLoopRegression(in %clk: !seq.clock) {
  %0 = arc.state @CombLoopRegressionArc1(%3, %3) clock %clk latency 1 : (i1, i1) -> i1
  %1, %2 = arc.call @CombLoopRegressionArc2(%0) : (i1) -> (i1, i1)
  %3 = arc.call @CombLoopRegressionArc1(%1, %2) : (i1, i1) -> i1
}
arc.define @CombLoopRegressionArc1(%arg0: i1, %arg1: i1) -> i1 {
  arc.output %arg0 : i1
}
arc.define @CombLoopRegressionArc2(%arg0: i1) -> (i1, i1) {
  arc.output %arg0, %arg0 : i1, i1
}

// Regression check for invalid memory port lowering errors.
// CHECK-LABEL: arc.model @MemoryPortRegression
hw.module private @MemoryPortRegression(in %clock: !seq.clock, in %reset: i1, in %in: i3, out x: i3) {
  %0 = arc.memory <2 x i3, i1>
  %1 = arc.memory_read_port %0[%3] : <2 x i3, i1>
  arc.memory_write_port %0, @MemoryPortRegressionArc1(%3, %in) clock %clock latency 1 : <2 x i3, i1>, i1, i3
  %3 = arc.state @MemoryPortRegressionArc2(%reset) clock %clock latency 1 : (i1) -> i1
  %4 = arc.call @MemoryPortRegressionArc3(%1) : (i3) -> i3
  hw.output %4 : i3
}
arc.define @MemoryPortRegressionArc1(%arg0: i1, %arg1: i3) -> (i1, i3) {
  arc.output %arg0, %arg1 : i1, i3
}
arc.define @MemoryPortRegressionArc2(%arg0: i1) -> i1 {
  arc.output %arg0 : i1
}
arc.define @MemoryPortRegressionArc3(%arg0: i3) -> i3 {
  arc.output %arg0 : i3
}

// CHECK-LABEL: arc.model @LLHDTimeOps
// CHECK-SAME: io !hw.modty<input clock : !seq.clock, output t : i64>
hw.module @LLHDTimeOps(in %clock: !seq.clock, out t: i64) {
  // An llhd.current_time defined outside llhd.final, used inside it.
  // This tests the case where the time value is an "external operand".
  // Note: seq.initial has IsolatedFromAbove, so external llhd.current_time
  // values cannot be directly used inside. We only test this for llhd.final.
  %external_time = llhd.current_time

  // Phase::Initial - llhd.current_time used inside seq.initial.
  // During initialization, time is always 0.
  // CHECK: arc.initial {
  // CHECK:   %c0_i64 = hw.constant 0 : i64
  // CHECK:   [[ZERO_TIME:%.+]] = llhd.int_to_time %c0_i64
  // CHECK:   [[ZERO_TIME_INT:%.+]] = llhd.time_to_int [[ZERO_TIME]]
  // CHECK:   func.call @ConsumeI64([[ZERO_TIME_INT]])
  // CHECK: }
  seq.initial() {
    %4 = llhd.current_time
    %5 = llhd.time_to_int %4
    func.call @ConsumeI64(%5) : (i64) -> ()
  } : () -> ()

  // Phase::Final - llhd.current_time used inside llhd.final.
  // In final phase, we use arc.current_time to get the current time.
  // This tests both:
  // 1. llhd.current_time defined inside llhd.final
  // 2. llhd.current_time defined outside and used inside (llhd.final does NOT
  //    have IsolatedFromAbove, so external values can be used directly)
  // All llhd.current_time ops are pre-lowered before cloning other ops.
  // CHECK: arc.final {
  // CHECK:   [[OUT_INT1:%.+]] = arc.current_time %arg0
  // CHECK:   [[OUT_TIME:%.+]] = llhd.int_to_time [[OUT_INT1]]
  // CHECK:   [[IN_INT1:%.+]] = arc.current_time %arg0
  // CHECK:   [[IN_TIME:%.+]] = llhd.int_to_time [[IN_INT1]]
  // CHECK:   [[OUT_INT2:%.+]] = llhd.time_to_int [[OUT_TIME]]
  // CHECK:   func.call @ConsumeI64([[OUT_INT2]]) {out}
  // CHECK:   [[IN_INT2:%.+]] = llhd.time_to_int [[IN_TIME]]
  // CHECK:   func.call @ConsumeI64([[IN_INT2]]) {in}
  // CHECK: }
  llhd.final {
    // Use llhd.current_time defined outside llhd.final
    %7 = llhd.time_to_int %external_time
    func.call @ConsumeI64(%7) {out} : (i64) -> ()
    // Use llhd.current_time defined inside llhd.final
    %8 = llhd.current_time
    %9 = llhd.time_to_int %8
    func.call @ConsumeI64(%9) {in} : (i64) -> ()
    llhd.halt
  }

  // Phase::New - llhd.current_time used directly in module body.
  // CHECK: [[TIME_INT_NEW:%.+]] = arc.current_time %arg0
  // CHECK: [[TIME_NEW:%.+]] = llhd.int_to_time [[TIME_INT_NEW]]
  %0 = llhd.current_time
  %1 = llhd.time_to_int %0

  // Phase::Old - llhd.current_time used as data input to a state.
  // CHECK: [[TIME_INT_OLD:%.+]] = arc.current_time %arg0
  // CHECK: [[TIME_OLD:%.+]] = llhd.int_to_time [[TIME_INT_OLD]]
  // CHECK: [[TIME_OLD_INT:%.+]] = llhd.time_to_int [[TIME_OLD]]
  // CHECK: arc.call @IdI64Arc([[TIME_OLD_INT]])
  %2 = llhd.current_time
  %3 = llhd.time_to_int %2
  %q0 = arc.state @IdI64Arc(%3) clock %clock latency 1 : (i64) -> i64

  // Write the output from Phase::New.
  // CHECK: [[TIME_OUT:%.+]] = llhd.time_to_int [[TIME_NEW]]
  // CHECK: arc.ref.store [[TIME_OUT]], %out_t

  hw.output %1 : i64
}

// CHECK-LABEL: arc.model @TestSimToArcTerminateSuccess
// CHECK-SAME: io !hw.modty<input clock : !seq.clock, input cond : i1>
hw.module @TestSimToArcTerminateSuccess(in %clock: !seq.clock, in %cond: i1) {
  // CHECK: %[[IN_CLK:.*]] = arc.root_input "clock"
  // CHECK: %[[IN_COND:.*]] = arc.root_input "cond"
  // CHECK: %[[LAST_CLK_PTR:.*]] = arc.alloc_state
  
  // CHECK: %[[CLK_VAL:.*]] = arc.ref.load %[[IN_CLK]] : !arc.ref<!seq.clock, state>
  // CHECK: %[[CURR_CLK:.*]] = seq.from_clock %[[CLK_VAL]]

  // CHECK: %[[LAST_CLK_VAL:.*]] = arc.ref.load %[[LAST_CLK_PTR]] : !arc.ref<i1, state>
  // CHECK: arc.ref.store %[[CURR_CLK]], %[[LAST_CLK_PTR]] : !arc.ref<i1, state>

  // CHECK: %[[EDGE_XOR:.*]] = comb.xor %[[LAST_CLK_VAL]], %[[CURR_CLK]] : i1
  // CHECK: %[[POSEDGE:.*]] = comb.and %[[EDGE_XOR]], %[[CURR_CLK]] : i1

  // CHECK: scf.if %[[POSEDGE]] {
  // CHECK:   %[[COND_VAL:.*]] = arc.ref.load %[[IN_COND]] : !arc.ref<i1, state>
  // CHECK:   scf.if %[[COND_VAL]] {
  // CHECK:     arc.terminate %arg0, true
  // CHECK:   }
  // CHECK: }
  
  sim.clocked_terminate %clock, %cond, success, verbose
}

// CHECK-LABEL: arc.model @TestSimToArcTerminateFailure
// CHECK-SAME: io !hw.modty<input clock : !seq.clock, input cond : i1>
hw.module @TestSimToArcTerminateFailure(in %clock: !seq.clock, in %cond: i1) {
  // CHECK: %[[IN_CLK:.*]] = arc.root_input "clock"
  // CHECK: %[[IN_COND:.*]] = arc.root_input "cond"
  // CHECK: %[[LAST_CLK_PTR:.*]] = arc.alloc_state
  
  // CHECK: %[[CLK_VAL:.*]] = arc.ref.load %[[IN_CLK]] : !arc.ref<!seq.clock, state>
  // CHECK: %[[CURR_CLK:.*]] = seq.from_clock %[[CLK_VAL]]

  // CHECK: %[[LAST_CLK_VAL:.*]] = arc.ref.load %[[LAST_CLK_PTR]] : !arc.ref<i1, state>
  // CHECK: arc.ref.store %[[CURR_CLK]], %[[LAST_CLK_PTR]] : !arc.ref<i1, state>

  // CHECK: %[[EDGE_XOR:.*]] = comb.xor %[[LAST_CLK_VAL]], %[[CURR_CLK]] : i1
  // CHECK: %[[POSEDGE:.*]] = comb.and %[[EDGE_XOR]], %[[CURR_CLK]] : i1

  // CHECK: scf.if %[[POSEDGE]] {
  // CHECK:   %[[COND_VAL:.*]] = arc.ref.load %[[IN_COND]] : !arc.ref<i1, state>
  // CHECK:   scf.if %[[COND_VAL]] {
  // CHECK:     arc.terminate %arg0, false
  // CHECK:   }
  // CHECK: }
  
  sim.clocked_terminate %clock, %cond, failure, verbose
}

// CHECK-LABEL: arc.model @CoroutineSensitiveInstance
hw.module @CoroutineSensitiveInstance(in %in: i42, out o: i42) {
  // CHECK-DAG: [[PC:%.+]] = arc.alloc_state : !arc.ref<!arc.coroutine_pc<@DummyCoroutine>, state>
  // CHECK-DAG: [[STATE:%.+]] = arc.alloc_state : !arc.ref<!arc.coroutine_state<@DummyCoroutine>, state>
  // CHECK-DAG: [[WAKEUP:%.+]] = arc.alloc_state : !arc.ref<i64, state>
  // CHECK-DAG: [[RESULT:%.+]] = arc.alloc_state : !arc.ref<i42, state>
  // CHECK-DAG: [[MASK:%.+]] = arc.alloc_state : !arc.ref<i1, state>
  // CHECK-DAG: [[PREV:%.+]] = arc.alloc_state : !arc.ref<i42, state>

  // CHECK: [[ARG:%.+]] = arc.ref.load %in_in : !arc.ref<i42, state>
  // CHECK: [[MASKVAL:%.+]] = arc.ref.load [[MASK]] : !arc.ref<i1, state>
  // CHECK: [[PREVVAL:%.+]] = arc.ref.load [[PREV]] : !arc.ref<i42, state>
  // CHECK: arc.ref.store [[ARG]], [[PREV]] : !arc.ref<i42, state>
  // CHECK: [[CHANGED:%.+]] = comb.icmp ne [[ARG]], [[PREVVAL]] : i42
  // CHECK: [[BIT:%.+]] = comb.extract [[MASKVAL]] from 0 : (i1) -> i1
  // CHECK: [[MASKED:%.+]] = comb.and [[CHANGED]], [[BIT]] : i1
  // CHECK: [[ANYCHANGE:%.+]] = comb.or {{%.+}}, [[MASKED]] : i1
  // CHECK: [[NOW:%.+]] = arc.current_time %arg0
  // CHECK: [[WK:%.+]] = arc.ref.load [[WAKEUP]] : !arc.ref<i64, state>
  // CHECK: [[TIMEREADY:%.+]] = comb.icmp uge [[NOW]], [[WK]] : i64
  // CHECK: [[READY:%.+]] = comb.or [[TIMEREADY]], [[ANYCHANGE]] : i1
  // CHECK: scf.if [[READY]] {
  // CHECK:   [[OLDSTATE:%.+]] = arc.ref.load [[STATE]] : !arc.ref<!arc.coroutine_state<@DummyCoroutine>, state>
  // CHECK:   [[OLDPC:%.+]] = arc.ref.load [[PC]] : !arc.ref<!arc.coroutine_pc<@DummyCoroutine>, state>
  // CHECK:   [[RS:%.+]], [[RPC:%.+]], [[RES:%.+]]:3 = arc.coroutine.call @DummyCoroutine([[OLDSTATE]], [[OLDPC]], [[ARG]])
  // CHECK:   [[ISHALT:%.+]] = arc.coroutine.pc_is_halt [[RPC]]
  // CHECK:   [[ISRET:%.+]] = arc.coroutine.pc_is_return [[RPC]]
  // CHECK:   [[DONE:%.+]] = comb.or [[ISHALT]], [[ISRET]] : i1
  // CHECK:   [[NEVER:%.+]] = hw.constant -1 : i64
  // CHECK:   [[WKEFF:%.+]] = comb.mux [[DONE]], [[NEVER]], [[RES]]#2 : i64
  // CHECK:   arc.ref.store [[RS]], [[STATE]] : !arc.ref<!arc.coroutine_state<@DummyCoroutine>, state>
  // CHECK:   arc.ref.store [[RPC]], [[PC]] : !arc.ref<!arc.coroutine_pc<@DummyCoroutine>, state>
  // CHECK:   arc.ref.store [[WKEFF]], [[WAKEUP]] : !arc.ref<i64, state>
  // CHECK:   arc.ref.store [[RES]]#1, [[MASK]] : !arc.ref<i1, state>
  // CHECK:   arc.ref.store [[RES]]#0, [[RESULT]] : !arc.ref<i42, state>
  // CHECK: }

  // CHECK: [[CUR:%.+]] = arc.ref.load [[WAKEUP]] : !arc.ref<i64, state>
  // CHECK: [[NEXT:%.+]] = arc.get_next_wakeup %arg0
  // CHECK: [[MIN:%.+]] = arith.minui [[CUR]], [[NEXT]] : i64
  // CHECK: arc.set_next_wakeup %arg0, [[MIN]]
  %0 = arc.coroutine.instance @DummyCoroutine(%in) sensitive [true] : (i42) -> i42

  // CHECK: [[OUT:%.+]] = arc.ref.load [[RESULT]] : !arc.ref<i42, state>
  // CHECK: func.call @ConsumeI42([[OUT]])
  func.call @ConsumeI42(%0) : (i42) -> ()

  // CHECK: [[OUT2:%.+]] = arc.ref.load [[RESULT]] : !arc.ref<i42, state>
  // CHECK: arc.ref.store [[OUT2]], %out_o : !arc.ref<i42, state>
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @CoroutineInsensitiveInstance
hw.module @CoroutineInsensitiveInstance(in %in: i42, out o: i42) {
  // Allocate i42 result but not previous value
  // CHECK:     arc.alloc_state : !arc.ref<i42, state>
  // CHECK-NOT: arc.alloc_state : !arc.ref<i42, state>

  // CHECK: [[FALSE:%.+]] = hw.constant false
  // CHECK: [[READY:%.+]] = comb.or %{{.+}}, [[FALSE]] : i1
  // CHECK: scf.if [[READY]] {
  // CHECK:   arc.coroutine.call @DummyCoroutine
  // CHECK: }

  %0 = arc.coroutine.instance @DummyCoroutine(%in) sensitive [false] : (i42) -> i42

  func.call @ConsumeI42(%0) : (i42) -> ()
  hw.output %0 : i42
}

arc.coroutine.define @DummyCoroutine(%arg: i42) -> (i42, i1, i64) {
  %false = hw.constant 0 : i1
  %never = hw.constant -1 : i64
  arc.coroutine.halt %arg, %false, %never : i42, i1, i64
}

// CHECK-LABEL: arc.model @BasicSignals
hw.module @BasicSignals(in %a : i8, in %en : i1, out o : i8, out p : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig name "s" %c0 : <i8>
  llhd.assign %s, %a : i8
  %x = llhd.prb %s : i8
  %t = llhd.sig : <i8>
  llhd.assign %t, %x if %en : i8
  %y = llhd.prb %t : i8
  hw.output %x, %y : i8, i8
  // CHECK:      [[S:%.+]] = arc.alloc_state {name = "s"}
  // CHECK:      [[T:%.+]] = arc.alloc_state
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[C0:%.+]] = hw.constant 0 : i8
  // CHECK-NEXT:   arc.ref.store [[C0]], [[S]]
  // CHECK:      [[A:%.+]] = arc.ref.load %in_a
  // CHECK-NEXT: arc.ref.store [[A]], [[S]]
  // CHECK:      [[X:%.+]] = arc.ref.load [[S]]
  // CHECK:      [[EN:%.+]] = arc.ref.load %in_en
  // CHECK-NEXT: scf.if [[EN]] {
  // CHECK-NEXT:   arc.ref.store [[X]], [[T]]
  // CHECK-NEXT: }
  // CHECK:      [[X2:%.+]] = arc.ref.load [[S]]
  // CHECK:      [[Y:%.+]] = arc.ref.load [[T]]
  // CHECK:      arc.ref.store [[X2]], %out_o
  // CHECK:      arc.ref.store [[Y]], %out_p
}

// A probe ordered before an assign in the source still reads the value after
// the assign has been lowered.
// CHECK-LABEL: arc.model @ProbeBeforeAssign
hw.module @ProbeBeforeAssign(in %a : i8, out o : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig %c0 : <i8>
  %x = llhd.prb %s : i8
  llhd.assign %s, %a : i8
  hw.output %x : i8
  // CHECK:      [[S:%.+]] = arc.alloc_state {name = "s"}
  // CHECK:      [[A:%.+]] = arc.ref.load %in_a
  // CHECK-NEXT: arc.ref.store [[A]], [[S]]
  // CHECK-NEXT: [[X:%.+]] = arc.ref.load [[S]]
  // CHECK-NEXT: arc.ref.store [[X]], %out_o
}

// Every probe depends on all assigns, including conditional ones, but probes
// don't depend on each other.
// CHECK-LABEL: arc.model @TwoAssignsTwoProbes
hw.module @TwoAssignsTwoProbes(in %a : i8, in %b : i8, in %en : i1, out o : i8, out p : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig %c0 : <i8>
  %x = llhd.prb %s : i8
  llhd.assign %s, %a : i8
  llhd.assign %s, %b if %en : i8
  %y = llhd.prb %s : i8
  hw.output %x, %y : i8, i8
  // CHECK:      [[S:%.+]] = arc.alloc_state {name = "s"}
  // CHECK:      [[A:%.+]] = arc.ref.load %in_a
  // CHECK-NEXT: arc.ref.store [[A]], [[S]]
  // CHECK-DAG:  [[B:%.+]] = arc.ref.load %in_b
  // CHECK-DAG:  [[EN:%.+]] = arc.ref.load %in_en
  // CHECK:      scf.if [[EN]] {
  // CHECK-NEXT:   arc.ref.store [[B]], [[S]]
  // CHECK-NEXT: }
  // CHECK-NEXT: [[X:%.+]] = arc.ref.load [[S]]
  // CHECK-NEXT: [[Y:%.+]] = arc.ref.load [[S]]
  // CHECK-NEXT: arc.ref.store [[X]], %out_o
  // CHECK-NEXT: arc.ref.store [[Y]], %out_p
}

// A signal that is only probed has no assigns to wait for.
// CHECK-LABEL: arc.model @ProbeOnlyNoAssign
hw.module @ProbeOnlyNoAssign(out o : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig %c0 : <i8>
  %x = llhd.prb %s : i8
  hw.output %x : i8
  // CHECK:      [[S:%.+]] = arc.alloc_state {name = "s"}
  // CHECK:      [[X:%.+]] = arc.ref.load [[S]]
  // CHECK-NEXT: arc.ref.store [[X]], %out_o
}

// The value computation feeding an assign is lowered before the assign, which
// in turn is lowered before logic consuming the probe.
// CHECK-LABEL: arc.model @AssignComputedValue
hw.module @AssignComputedValue(in %a : i8, in %b : i8, out o : i8) {
  %c0 = hw.constant 0 : i8
  %s = llhd.sig %c0 : <i8>
  %sum = comb.add %a, %b : i8
  llhd.assign %s, %sum : i8
  %x = llhd.prb %s : i8
  %r = comb.xor %x, %a : i8
  hw.output %r : i8
  // CHECK:      [[S:%.+]] = arc.alloc_state {name = "s"}
  // CHECK:      [[A:%.+]] = arc.ref.load %in_a
  // CHECK:      [[B:%.+]] = arc.ref.load %in_b
  // CHECK:      [[SUM:%.+]] = comb.add [[A]], [[B]]
  // CHECK-NEXT: arc.ref.store [[SUM]], [[S]]
  // CHECK:      [[X:%.+]] = arc.ref.load [[S]]
  // CHECK:      [[R:%.+]] = comb.xor [[X]],
  // CHECK-NEXT: arc.ref.store [[R]], %out_o
}

// A signal's initial value that needs computing is lowered inside the initial
// block before being written to the signal's storage.
// CHECK-LABEL: arc.model @SignalComputedInit
hw.module @SignalComputedInit(out o : i8) {
  %c1 = hw.constant 1 : i8
  %c2 = hw.constant 2 : i8
  %init = comb.add %c1, %c2 : i8
  %s = llhd.sig %init : <i8>
  %x = llhd.prb %s : i8
  hw.output %x : i8
  // CHECK:      [[S:%.+]] = arc.alloc_state {name = "s"}
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[C1:%.+]] = hw.constant 1 : i8
  // CHECK-NEXT:   [[C2:%.+]] = hw.constant 2 : i8
  // CHECK-NEXT:   [[INIT:%.+]] = comb.add [[C1]], [[C2]]
  // CHECK-NEXT:   arc.ref.store [[INIT]], [[S]]
  // CHECK-NEXT: }
  // CHECK:      [[X:%.+]] = arc.ref.load [[S]]
  // CHECK-NEXT: arc.ref.store [[X]], %out_o
}

// Memories whose address space exceeds their depth guard against
// out-of-bounds accesses: reads produce zero and writes are skipped.
// CHECK-LABEL: arc.model @MemoryOutOfBounds
hw.module @MemoryOutOfBounds(in %clock: !seq.clock, in %a: i3, in %b: i42, out c: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_state {memory} : !arc.ref<!hw.array<5xi42>, state>
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI3AndI42Arc
  // CHECK:   [[FIVE:%.+]] = hw.constant -3 : i3
  // CHECK:   [[INB:%.+]] = comb.icmp ult [[TMP]]#0, [[FIVE]]
  // CHECK:   scf.if [[INB]] {
  // CHECK:     [[ELEM:%.+]] = arc.ref.array_element [[MEM]][{{%.+}}]
  // CHECK:     arc.ref.store [[TMP]]#1, [[ELEM]]
  // CHECK:   }
  // CHECK: }
  %mem = arc.memory <5 x i42, i3>
  %0 = arc.memory_read_port %mem[%a] : <5 x i42, i3>
  arc.memory_write_port %mem, @IdI3AndI42Arc(%a, %b) clock %clock latency 1 : <5 x i42, i3>, i3, i42
  // CHECK: [[A:%.+]] = arc.ref.load %in_a
  // CHECK: [[FIVE:%.+]] = hw.constant -3 : i3
  // CHECK: [[INB:%.+]] = comb.icmp ult [[A]], [[FIVE]]
  // CHECK: [[ADDR0:%.+]] = hw.constant 0 : i3
  // CHECK: [[ADDR:%.+]] = comb.mux [[INB]], [[A]], [[ADDR0]]
  // CHECK: [[IDX:%.+]] = arith.index_castui [[ADDR]]
  // CHECK: [[ELEM:%.+]] = arc.ref.array_element [[MEM]][[[IDX]]]
  // CHECK: [[WORD:%.+]] = arc.ref.load [[ELEM]]
  // CHECK: [[ZERO:%.+]] = hw.constant 0 : i42
  // CHECK: [[READ:%.+]] = comb.mux [[INB]], [[WORD]], [[ZERO]]
  // CHECK: arc.ref.store [[READ]], %out_c
  hw.output %0 : i42
}

arc.define @IdI3AndI42Arc(%arg0: i3, %arg1: i42) -> (i3, i42) {
  arc.output %arg0, %arg1 : i3, i42
}

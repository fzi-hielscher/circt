// RUN: arcilator %s --run --jit-entry=main | FileCheck %s
// REQUIRES: arcilator-jit

// A memory with a depth that is not a power of two. Out-of-bounds reads produce
// zero and out-of-bounds writes are skipped.

// CHECK:      read0 = 0a
// CHECK-NEXT: read1 = 0b
// CHECK-NEXT: read4 = 0e
// CHECK-NEXT: read5 = 00
// CHECK-NEXT: read7 = 00

hw.generator.schema @FIRRTLMem, "FIRRTL_Memory", ["depth", "numReadPorts", "numWritePorts", "numReadWritePorts", "readLatency", "writeLatency", "width", "maskGran", "readUnderWrite", "writeUnderWrite", "writeClockIDs"]

hw.module.generated @Mem5, @FIRRTLMem(in %R0_addr: i3, in %R0_en: i1, in %R0_clk: !seq.clock, out R0_data: i8, in %W0_addr: i3, in %W0_en: i1, in %W0_clk: !seq.clock, in %W0_data: i8) attributes {depth = 5 : i64, maskGran = 8 : ui32, numReadPorts = 1 : ui32, numReadWritePorts = 0 : ui32, numWritePorts = 1 : ui32, readLatency = 0 : ui32, readUnderWrite = 0 : ui32, width = 8 : ui32, writeClockIDs = [], writeLatency = 1 : ui32, writeUnderWrite = 1 : i32}

hw.module @Top(in %clk: i1, in %waddr: i3, in %wdata: i8, in %wen: i1, in %raddr: i3, out rdata: i8) {
  %clock = seq.to_clock %clk
  %true = hw.constant true
  %0 = hw.instance "mem" @Mem5(R0_addr: %raddr: i3, R0_en: %true: i1, R0_clk: %clock: !seq.clock, W0_addr: %waddr: i3, W0_en: %wen: i1, W0_clk: %clock: !seq.clock, W0_data: %wdata: i8) -> (R0_data: i8)
  hw.output %0 : i8
}

func.func @main() {
  %false = arith.constant 0 : i1
  %true = arith.constant 1 : i1
  %a0 = arith.constant 0 : i3
  %a1 = arith.constant 1 : i3
  %a4 = arith.constant 4 : i3
  %a5 = arith.constant 5 : i3
  %a7 = arith.constant 7 : i3
  %d0 = arith.constant 10 : i8
  %d1 = arith.constant 11 : i8
  %d4 = arith.constant 14 : i8
  %d5 = arith.constant 15 : i8
  %d7 = arith.constant 17 : i8
  arc.sim.instantiate @Top as %model {
    // Write 10 + address to a few addresses. Addresses 5 and 7 do not exist.
    arc.sim.set_input %model, "wen" = %true : i1, !arc.sim.instance<@Top>

    arc.sim.set_input %model, "waddr" = %a0 : i3, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "wdata" = %d0 : i8, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %false : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %true : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>

    arc.sim.set_input %model, "waddr" = %a1 : i3, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "wdata" = %d1 : i8, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %false : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %true : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>

    arc.sim.set_input %model, "waddr" = %a4 : i3, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "wdata" = %d4 : i8, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %false : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %true : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>

    arc.sim.set_input %model, "waddr" = %a5 : i3, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "wdata" = %d5 : i8, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %false : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %true : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>

    arc.sim.set_input %model, "waddr" = %a7 : i3, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "wdata" = %d7 : i8, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %false : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %true : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>

    arc.sim.set_input %model, "wen" = %false : i1, !arc.sim.instance<@Top>

    // Read back the same addresses.
    arc.sim.set_input %model, "raddr" = %a0 : i3, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r0 = arc.sim.get_port %model, "rdata" : i8, !arc.sim.instance<@Top>
    arc.sim.emit "read0", %r0 : i8

    arc.sim.set_input %model, "raddr" = %a1 : i3, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r1 = arc.sim.get_port %model, "rdata" : i8, !arc.sim.instance<@Top>
    arc.sim.emit "read1", %r1 : i8

    arc.sim.set_input %model, "raddr" = %a4 : i3, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r4 = arc.sim.get_port %model, "rdata" : i8, !arc.sim.instance<@Top>
    arc.sim.emit "read4", %r4 : i8

    arc.sim.set_input %model, "raddr" = %a5 : i3, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r5 = arc.sim.get_port %model, "rdata" : i8, !arc.sim.instance<@Top>
    arc.sim.emit "read5", %r5 : i8

    arc.sim.set_input %model, "raddr" = %a7 : i3, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r7 = arc.sim.get_port %model, "rdata" : i8, !arc.sim.instance<@Top>
    arc.sim.emit "read7", %r7 : i8
  }
  return
}

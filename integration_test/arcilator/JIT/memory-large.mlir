// RUN: arcilator %s --run --jit-entry=main | FileCheck --match-full-lines %s
// REQUIRES: arcilator-jit

// A 16 MiB memory in the model state. Reads and writes must access the words in
// place. Copying the memory onto the stack, even temporarily, would exceed the
// usual 8 MiB stack limit and crash.

// CHECK:      read0 = 0000000000000011
// CHECK-NEXT: read1 = 0000000000000022
// CHECK-NEXT: read2 = 0000000000000033
// CHECK-NEXT: read3 = 0000000000000044
// CHECK-NEXT: read4 = 0000000000000000

hw.module @Top(in %clk: i1, in %waddr: i21, in %wdata: i64, in %wen: i1, in %raddr: i21, out rdata: i64) {
  %clock = seq.to_clock %clk
  %mem = seq.firmem 0, 1, undefined, undefined : <2097152 x 64>
  seq.firmem.write_port %mem[%waddr] = %wdata, clock %clock enable %wen : <2097152 x 64>
  %rdata = seq.firmem.read_port %mem[%raddr], clock %clock : <2097152 x 64>
  hw.output %rdata : i64
}

func.func @main() {
  %false = arith.constant 0 : i1
  %true = arith.constant 1 : i1
  %a0 = arith.constant 0 : i21
  %a1 = arith.constant 1 : i21
  %a2 = arith.constant 1048576 : i21
  %a3 = arith.constant 2097151 : i21
  %a4 = arith.constant 1234567 : i21
  %d0 = arith.constant 0x11 : i64
  %d1 = arith.constant 0x22 : i64
  %d2 = arith.constant 0x33 : i64
  %d3 = arith.constant 0x44 : i64
  arc.sim.instantiate @Top as %model {
    // Write to the first, second, middle, and last word.
    arc.sim.set_input %model, "wen" = %true : i1, !arc.sim.instance<@Top>

    arc.sim.set_input %model, "waddr" = %a0 : i21, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "wdata" = %d0 : i64, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %false : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %true : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>

    arc.sim.set_input %model, "waddr" = %a1 : i21, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "wdata" = %d1 : i64, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %false : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %true : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>

    arc.sim.set_input %model, "waddr" = %a2 : i21, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "wdata" = %d2 : i64, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %false : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %true : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>

    arc.sim.set_input %model, "waddr" = %a3 : i21, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "wdata" = %d3 : i64, !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %false : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    arc.sim.set_input %model, "clk" = %true : i1, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>

    arc.sim.set_input %model, "wen" = %false : i1, !arc.sim.instance<@Top>

    // Read back the written words and one that was never written.
    arc.sim.set_input %model, "raddr" = %a0 : i21, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r0 = arc.sim.get_port %model, "rdata" : i64, !arc.sim.instance<@Top>
    arc.sim.emit "read0", %r0 : i64

    arc.sim.set_input %model, "raddr" = %a1 : i21, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r1 = arc.sim.get_port %model, "rdata" : i64, !arc.sim.instance<@Top>
    arc.sim.emit "read1", %r1 : i64

    arc.sim.set_input %model, "raddr" = %a2 : i21, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r2 = arc.sim.get_port %model, "rdata" : i64, !arc.sim.instance<@Top>
    arc.sim.emit "read2", %r2 : i64

    arc.sim.set_input %model, "raddr" = %a3 : i21, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r3 = arc.sim.get_port %model, "rdata" : i64, !arc.sim.instance<@Top>
    arc.sim.emit "read3", %r3 : i64

    arc.sim.set_input %model, "raddr" = %a4 : i21, !arc.sim.instance<@Top>
    arc.sim.step %model : !arc.sim.instance<@Top>
    %r4 = arc.sim.get_port %model, "rdata" : i64, !arc.sim.instance<@Top>
    arc.sim.emit "read4", %r4 : i64
  }
  return
}

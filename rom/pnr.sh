#!/bin/sh
# usage: pnr.sh DIR MODE(lut|ebr): wrap the block (outputs XOR-folded to 32 pins), synth, place & route on ECP5-85F
cd "$1" || exit 1
YW=$(python3 -c "import json;m=json.load(open('meta.json'));print(m['rows']*m['out_bits'])")
cat > wrap.v <<V
module wrap(input clk, input valid, input first, input [7:0] x, output reg done_o, output reg [31:0] h);
  wire done; wire [$((YW-1)):0] y;
  romblock b(.clk(clk), .valid(valid), .first(first), .x(x), .done(done), .y(y));
  integer i; reg [31:0] f;
  always @* begin f = 0; for (i = 0; i < $YW; i = i + 1) f[i % 32] = f[i % 32] ^ y[i]; end
  always @(posedge clk) begin h <= f; done_o <= done; end
endmodule
V
F=""; [ "$2" = lut ] && F="-nobram -nolutram"
yosys -q -p "read_verilog romblock.v wrap.v; synth_ecp5 -top wrap $F; write_json wrap_$2.json" > /dev/null 2>&1
PATH=$HOME/oss-cad-suite/bin:$PATH /usr/bin/time -p nextpnr-ecp5 --85k --package CABGA381 --json wrap_$2.json --router router2 --freq 100 --timing-allow-fail > pnr_$2.log 2>&1
echo "$1 $2 pnr exit $?"

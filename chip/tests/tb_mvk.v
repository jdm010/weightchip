module tb;
  `include "params.vh"
  parameter KC = 8;
  reg clk = 0, rst = 1, valid = 0, first = 0; reg [8 * KC - 1:0] xq = 0; reg [31:0] sx = 0;
  wire done; wire [R * 32 - 1:0] y; wire [15:0] caddr;
  reg [4 * R - 1:0] codes [0:C - 1]; reg [16 * R - 1:0] scales [0:C / 32 - 1];
  reg [4 * R * KC - 1:0] cw;
  integer kk;
  always @* for (kk = 0; kk < KC; kk = kk + 1) cw[4 * R * kk +: 4 * R] = codes[caddr + kk];
  mv_core #(.R(R), .K(KC)) dut(.clk(clk), .rst(rst), .C(C[15:0]), .valid(valid), .first(first), .xq(xq), .sx(sx),
    .caddr(caddr), .cword(cw), .sword(scales[caddr >> 5]), .done(done), .y(y));
  always #1 clk = ~clk;
  reg [7:0] xs [0:NV * C - 1]; reg [31:0] sxs [0:NV - 1]; reg [R * 32 - 1:0] ys [0:NV - 1];
  integer i, j, errs, cyc;
  initial begin
    $readmemh("codes.hex", codes); $readmemh("scales.hex", scales);
    $readmemh("x.hex", xs); $readmemh("sx.hex", sxs); $readmemh("y.hex", ys); errs = 0;
    @(negedge clk); rst = 0;
    for (i = 0; i < NV; i = i + 1) begin
      sx = sxs[i]; cyc = 0;
      for (j = 0; j < C; j = j + KC) begin
        valid = 1; first = (j == 0);
        for (kk = 0; kk < KC; kk = kk + 1) xq[8 * kk +: 8] = xs[i * C + j + kk];
        @(negedge clk); cyc = cyc + 1;
      end
      valid = 0;
      while (!done) begin @(negedge clk); cyc = cyc + 1; end
      if (y !== ys[i]) errs = errs + 1;
    end
    $display("MVK R=%0d C=%0d K=%0d VECTORS %0d MISMATCHES %0d CYCLES_PER_VECTOR %0d", R, C, KC, NV, errs, cyc);
    $finish;
  end
endmodule

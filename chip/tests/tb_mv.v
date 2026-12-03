module tb;
  `include "params.vh"
  reg clk = 0, rst = 1, valid = 0, first = 0; reg signed [7:0] xq = 0; reg [31:0] sx = 0;
  wire done; wire [R * 32 - 1:0] y;
  mv_block #(.R(R), .C(C), .CODES("codes.hex"), .SCALES("scales.hex")) dut(
    .clk(clk), .rst(rst), .valid(valid), .first(first), .xq(xq), .sx(sx), .done(done), .y(y));
  always #1 clk = ~clk;
  reg [7:0] xs [0:NV * C - 1]; reg [31:0] sxs [0:NV - 1]; reg [R * 32 - 1:0] ys [0:NV - 1];
  integer i, j, errs, cyc;
  initial begin
    $readmemh("x.hex", xs); $readmemh("sx.hex", sxs); $readmemh("y.hex", ys); errs = 0;
    @(negedge clk); rst = 0;
    for (i = 0; i < NV; i = i + 1) begin
      sx = sxs[i]; cyc = 0;
      for (j = 0; j < C; j = j + 1) begin valid = 1; first = (j == 0); xq = xs[i * C + j]; @(negedge clk); cyc = cyc + 1; end
      valid = 0;
      while (!done) begin @(negedge clk); cyc = cyc + 1; end
      if (y !== ys[i]) begin
        errs = errs + 1;
        for (j = 0; j < R; j = j + 1) if (y[32*j +: 32] !== ys[i][32*j +: 32] && errs < 2)
          $display("vec %0d row %0d got %h want %h", i, j, y[32*j +: 32], ys[i][32*j +: 32]);
      end
    end
    $display("MV R=%0d C=%0d VECTORS %0d MISMATCHES %0d CYCLES_PER_VECTOR %0d", R, C, NV, errs, cyc);
    $finish;
  end
endmodule

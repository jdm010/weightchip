// Matrix-vector core: R rows per pass, K columns per cycle (see mv.v for the arithmetic scheme).
//
// Each cycle K int8 activations arrive (columns caddr .. caddr+K-1, caddr a multiple of K) with the
// weight-code words of those K columns (cword) and the scale word of their group (sword).
// Lanes: every row adds K selected shared products to its exact integer group sum.
// Groups of 32 columns end every 32/K cycles; NU = R*K/32 shared fp32 units then fold the R group
// sums into the row accumulators (acc += float(sum) * scale, one row per unit per cycle, group
// order preserved), and after the last group the same units do acc *= sx. Bit-exact with golden.
// Timing per pass: C/K feed cycles + 2*(32/K) + 3.
module mv_core #(parameter R = 64, parameter K = 1) (
  input clk, input rst,
  input [15:0] C,
  input valid, input first, input [8 * K - 1:0] xq,
  input [31:0] sx,
  output [15:0] caddr,
  input [4 * R * K - 1:0] cword,   // column caddr + k at [4R*k +: 4R]
  input [16 * R - 1:0] sword,
  output reg done,
  output [R * 32 - 1:0] y
);
  localparam RPU = 32 / K, NU = (R + RPU - 1) / RPU;

  // ---- stage 1: weights, shared products for K columns, control
  reg [15:0] c;
  wire [15:0] addr = first ? 16'd0 : c;
  always @(posedge clk) if (valid) c <= addr + K;
  assign caddr = addr;
  reg [4 * R * K - 1:0] wcol;
  reg [16 * R - 1:0] gscale;
  reg signed [11:0] p [0:K - 1][1:7];
  reg v1, gstart1, gend1, last1, g0_1;
  integer kk;
  always @(posedge clk) begin
    wcol <= cword;
    gscale <= sword;
    for (kk = 0; kk < K; kk = kk + 1) begin : pr
      reg signed [7:0] x;
      x = xq[8 * kk +: 8];
      p[kk][1] <= x; p[kk][2] <= x <<< 1; p[kk][3] <= x + (x <<< 1); p[kk][4] <= x <<< 2;
      p[kk][5] <= x + (x <<< 2); p[kk][6] <= (x + (x <<< 1)) <<< 1; p[kk][7] <= (x <<< 3) - x;
    end
    v1 <= valid;
    gstart1 <= valid & (addr[4:0] == 5'd0);
    gend1 <= valid & (addr[4:0] == 32 - K);
    last1 <= valid & (addr + K == C);
    g0_1 <= (addr >> 5) == 0;
  end

  // ---- stage 2: lanes (exact integer sums)
  reg signed [15:0] part [0:R - 1];
  reg signed [15:0] held [0:R - 1];
  reg [15:0] hscale [0:R - 1];
  genvar r;
  generate for (r = 0; r < R; r = r + 1) begin : lane
    reg signed [15:0] add;
    integer k2;
    reg [3:0] code;
    reg signed [11:0] sel;
    always @* begin
      add = 0;
      for (k2 = 0; k2 < K; k2 = k2 + 1) begin
        code = wcol[4 * R * k2 + 4 * r +: 4];
        sel = (code[2:0] == 0) ? 12'sd0 : p[k2][code[2:0]];
        add = code[3] ? add - sel : add + sel;
      end
    end
    wire signed [15:0] nxt = (gstart1 ? 16'sd0 : part[r]) + add;
    always @(posedge clk) if (v1) begin
      part[r] <= nxt;
      if (gend1) begin
        held[r] <= nxt;
        hscale[r] <= gscale[16 * r + 15:16 * r];
      end
    end
  end endgenerate

  // ---- shared fp32 units: NU units, each folds RPU rows, one per cycle
  reg [31:0] acc [0:R - 1];
  reg [5:0] k;
  reg busy, mode_scale, fold_first, fold_last;
  genvar u;
  generate for (u = 0; u < NU; u = u + 1) begin : fpu
    wire [31:0] row = u * RPU + k;
    wire inr = row < R;
    wire [31:0] ri = inr ? row : 0;
    wire [31:0] pf, prod, sum, scl;
    int_to_fp32 cv(.n({{16{held[ri][15]}}, held[ri]}), .y(pf));
    fp32_mul m0(.a(pf), .b({hscale[ri], 16'd0}), .y(prod));
    fp32_add a0(.a(fold_first ? 32'd0 : acc[ri]), .b(prod), .y(sum));
    fp32_mul m1(.a(acc[ri]), .b(sx), .y(scl));
    always @(posedge clk) if (busy && inr) acc[ri] <= mode_scale ? scl : sum;
  end endgenerate

  always @(posedge clk) begin
    if (rst) begin
      k <= 0; busy <= 0; done <= 0; mode_scale <= 0; fold_first <= 0; fold_last <= 0;
    end else begin
      done <= 0;
      if (v1 && gend1) begin
        k <= 0; busy <= 1; mode_scale <= 0; fold_first <= g0_1; fold_last <= last1;
      end else if (busy) begin
        if (k == RPU - 1) begin
          k <= 0;
          if (fold_last && !mode_scale) mode_scale <= 1;
          else begin
            busy <= 0;
            done <= mode_scale;
          end
        end else k <= k + 1;
      end
    end
  end

  generate for (r = 0; r < R; r = r + 1) begin : out
    assign y[32 * r + 31:32 * r] = acc[r];
  end endgenerate
endmodule

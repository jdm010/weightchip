// Fused DeltaNet state engine (fast version). Replaces the 7 generic passes over the 16x128x128
// state with 2 streaming passes, 128 lanes (one per column j), one state row per cycle:
//   pass 1, row i:  S[i,:] = S[i,:] * decay          kv[:] += S[i,:] * k[i]       (tree order over i)
//   between:        delta[:] = (v[:] - kv[:]) * beta
//   pass 2, row i:  S[i,:] = S[i,:] + k[i] * delta[:]  o[:] += S[i,:] * q[i]       (tree order over i)
// Same fp32 operations in the same order as golden.Chip.deltanet, so results are bit-exact.
// One head per call: ~2 x 128 + 4 cycles.

// Streaming sum of exactly 128 values in golden.tree_sum order (binary-counter merging).
module tree128(input clk, input rst, input en, input [6:0] idx, input [31:0] x, output [31:0] sum);
  reg [31:0] st [0:6];
  wire [31:0] s [0:7];
  assign s[0] = x;
  genvar l;
  generate for (l = 0; l < 7; l = l + 1) begin : lv
    fp32_add a(.a(st[l]), .b(s[l]), .y(s[l + 1]));  // merge with the waiting left partner
  end endgenerate
  // carry chain length = number of trailing ones of idx; the value stops at the first zero bit
  integer k;
  reg stop;
  always @(posedge clk) if (en) begin
    stop = 0;
    for (k = 0; k < 7; k = k + 1)
      if (!stop) begin
        if (!idx[k]) begin st[k] <= s[k]; stop = 1; end
      end
  end
  assign sum = s[7];  // valid in the cycle idx == 127 is presented
endmodule

module delta_engine(
  input clk, input rst, input start,
  input [31:0] decay, input [31:0] beta,
  input [128 * 32 - 1:0] k, input [128 * 32 - 1:0] q, input [128 * 32 - 1:0] v,
  output reg done,
  output reg [128 * 32 - 1:0] o,
  // state memory port: the engine shows row index i; the caller supplies row_in = S[i, :]
  // combinationally and writes row_out back to S[i, :] when row_we is high
  output reg [6:0] i, input [128 * 32 - 1:0] row_in,
  output row_we, output [128 * 32 - 1:0] row_out
);
  reg [1:0] phase;                 // 0 idle, 1 pass 1, 2 pass 2
  wire [31:0] ki = k[32 * i +: 32], qi = q[32 * i +: 32];
  wire [128 * 32 - 1:0] row = row_in;
  reg [128 * 32 - 1:0] delta;
  wire [128 * 32 - 1:0] upd;
  assign row_we = (phase != 0);
  assign row_out = upd;
  genvar j;
  generate for (j = 0; j < 128; j = j + 1) begin : lane
    wire [31:0] sij = row[32 * j +: 32];
    wire [31:0] sd, p1, t, sn, p2, sum1, sum2, dv, dl;
    fp32_mul m_dec(.a(sij), .b(decay), .y(sd));          // S * exp(g)
    fp32_mul m_k(.a(sd), .b(ki), .y(p1));                // S * k[i]
    fp32_mul m_t(.a(ki), .b(delta[32 * j +: 32]), .y(t)); // k[i] * delta[j]
    fp32_add a_n(.a(sij), .b(t), .y(sn));                // S + k delta
    fp32_mul m_q(.a(sn), .b(qi), .y(p2));                // S * q[i]
    wire [31:0] pin = (phase == 1) ? p1 : p2;
    wire [31:0] tsum;
    tree128 tr(.clk(clk), .rst(rst), .en(phase != 0), .idx(i), .x(pin), .sum(tsum));
    // delta = (v - kv) * beta, from the finished pass-1 sum
    fp32_add a_d(.a(v[32 * j +: 32]), .b({~tsum[31], tsum[30:0]}), .y(dv));
    fp32_mul m_b(.a(dv), .b(beta), .y(dl));
    always @(posedge clk) begin
      if (phase == 1 && i == 127) delta[32 * j +: 32] <= dl;
      if (phase == 2 && i == 127) o[32 * j +: 32] <= tsum;
    end
    assign upd[32 * j +: 32] = (phase == 1) ? sd : sn;
  end endgenerate
  always @(posedge clk) begin
    done <= 0;
    if (rst) phase <= 0;
    else if (start) begin phase <= 1; i <= 0; end
    else if (phase != 0) begin
      i <= i + 1;
      if (i == 127) begin
        if (phase == 1) phase <= 2;
        else begin phase <= 0; done <= 1; end
      end
    end
  end
endmodule

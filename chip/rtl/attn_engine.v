// Fast attention engine for one query head over a KV cache of T positions (golden.Chip.attention):
//   pass 1, t = 0..T-1:  s[t] = tree256(K[t,:] * q[:]) * (1/16)        (one score per cycle)
//                        running max m
//   pass 2, t:           e[t] = exp(s[t] - m); sum = tree over t (zero padded)
//   then                 r = recip(sum)
//   pass 3, t:           p = e[t] * r;  out[d] = tree over t of V[t,d] * p   (256 lanes)
// Same fp32 operations in the same order as golden, so results are bit-exact. ~3T + 40 cycles per head.
`define FKEY(x) ((x[31]) ? ~(x) : ((x) | 32'h80000000))

// Balanced tree of 256 values, adjacent pairs level by level (== golden.tree_sum for n = 256).
module tree256(input [256 * 32 - 1:0] x, output [31:0] y);
  genvar l, i;
  generate for (l = 0; l < 8; l = l + 1) begin : lv
    localparam N = 256 >> (l + 1);
    wire [N * 32 - 1:0] s;
    for (i = 0; i < N; i = i + 1) begin : ad
      if (l == 0) begin : f
        fp32_add a(.a(x[64 * i +: 32]), .b(x[64 * i + 32 +: 32]), .y(s[32 * i +: 32]));
      end else begin : r
        fp32_add a(.a(lv[l - 1].s[64 * i +: 32]), .b(lv[l - 1].s[64 * i + 32 +: 32]), .y(s[32 * i +: 32]));
      end
    end
  end endgenerate
  assign y = lv[7].s[31:0];
endmodule

// Streaming tree sum of a variable number of values (golden.tree_sum with zero padding).
// `push` one value per cycle; then pulse `fin`; `ready` pulses with the sum 14 cycles later.
module tree_stream(input clk, input rst, input push, input [31:0] x, input fin,
                   output reg ready, output reg [31:0] sum);
  reg [31:0] st [0:12];
  reg [12:0] vld;
  reg [15:0] cnt;
  wire [31:0] s [0:13];
  assign s[0] = x;
  genvar l;
  generate for (l = 0; l < 13; l = l + 1) begin : lv
    fp32_add a(.a(st[l]), .b(s[l]), .y(s[l + 1]));
  end endgenerate
  reg folding, cv;
  reg [3:0] fl;
  reg [31:0] carry;
  wire [31:0] fsum;
  fp32_add af(.a(st[fl]), .b(carry), .y(fsum));
  integer k;
  reg stop;
  always @(posedge clk) begin
    ready <= 0;
    if (rst) begin vld <= 0; cnt <= 0; folding <= 0; end
    else if (push) begin  // binary-counter merge: levels with a waiting partner combine upward
      stop = 0;
      for (k = 0; k < 13; k = k + 1)
        if (!stop) begin
          if (!cnt[k]) begin st[k] <= s[k]; vld[k] <= 1; stop = 1; end
          else vld[k] <= 0;
        end
      cnt <= cnt + 1;
    end else if (fin) begin folding <= 1; fl <= 0; cv <= 0; end
    else if (folding) begin  // fold upward; a level without a partner pairs with zero padding
      if (vld[fl]) begin carry <= cv ? fsum : st[fl]; cv <= 1; end
      if (fl == 12) begin folding <= 0; fl <= 13; end else fl <= fl + 1;
    end else if (fl == 13) begin
      ready <= 1; sum <= cv ? carry : 32'd0; vld <= 0; cnt <= 0; fl <= 0;
    end
  end
endmodule

module attn_engine #(parameter TMAX = 1024) (
  input clk, input rst, input start, input [15:0] T,
  input [256 * 32 - 1:0] q,
  output reg done, output reg [256 * 32 - 1:0] out,
  // KV cache port: the engine shows position t; the caller supplies K[t, :] and V[t, :]
  output reg [15:0] t, input [256 * 32 - 1:0] krow, input [256 * 32 - 1:0] vrow
);
  reg [31:0] s [0:TMAX - 1];
  reg [2:0] ph;  // 0 idle, 1 scores, 2 exp+sum, 3 wait sum, 4 weighted sum, 5 wait outputs
  reg [31:0] m, r;
  // pass 1: score = tree256(K[t] * q) * 1/16
  wire [256 * 32 - 1:0] kq;
  genvar d;
  generate for (d = 0; d < 256; d = d + 1) begin : mk
    fp32_mul m0(.a(krow[32 * d +: 32]), .b(q[32 * d +: 32]), .y(kq[32 * d +: 32]));
  end endgenerate
  wire [31:0] dot, sc;
  tree256 tr(.x(kq), .y(dot));
  fp32_mul m16(.a(dot), .b(32'h3d800000), .y(sc));
  // pass 2: e = exp(s - m), streamed into a tree sum
  wire [31:0] sm, e, rs;
  fp32_add asub(.a(s[t]), .b({~m[31], m[30:0]}), .y(sm));
  fp32_exp ex(.xin(sm), .y(e));
  wire epush = (ph == 2);
  reg efin;
  wire eready;
  wire [31:0] esum;
  tree_stream ts(.clk(clk), .rst(rst), .push(epush), .x(e), .fin(efin), .ready(eready), .sum(esum));
  fp32_recip rc(.x(esum), .y(rs));
  // pass 3: p = e * r; out[d] = tree over t of V[t, d] * p
  wire [31:0] p;
  fp32_mul mp(.a(s[t]), .b(r), .y(p));
  wire vpush = (ph == 4);
  reg vfin;
  wire [255:0] vready;
  generate for (d = 0; d < 256; d = d + 1) begin : wv
    wire [31:0] prod, sumd;
    fp32_mul m1(.a(vrow[32 * d +: 32]), .b(p), .y(prod));
    tree_stream tv(.clk(clk), .rst(rst), .push(vpush), .x(prod), .fin(vfin), .ready(vready[d]), .sum(sumd));
    always @(posedge clk) if (vready[d]) out[32 * d +: 32] <= sumd;
  end endgenerate

  always @(posedge clk) begin
    done <= 0; efin <= 0; vfin <= 0;
    if (rst) ph <= 0;
    else case (ph)
      0: if (start) begin ph <= 1; t <= 0; end
      1: begin
        s[t] <= sc;
        if (t == 0 || `FKEY(sc) > `FKEY(m)) m <= sc;
        if (t + 1 == T) begin t <= 0; ph <= 2; end else t <= t + 1;
      end
      2: begin  // e replaces s, for pass 3
        s[t] <= e;
        if (t + 1 == T) begin t <= 0; ph <= 3; efin <= 1; end else t <= t + 1;
      end
      3: if (eready) begin r <= rs; ph <= 4; t <= 0; end
      4: if (t + 1 == T) begin t <= 0; ph <= 5; vfin <= 1; end else t <= t + 1;
      5: if (vready[0]) begin ph <= 0; done <= 1; end
    endcase
  end
endmodule

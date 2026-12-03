// Special-function unit: exp, rsqrt, recip, log, sigmoid, silu, softplus, built only from
// fp32_add / fp32_mul and small tables, step for step as in golden.py. Combinational reference
// versions; the datapath pipelines or time-shares them.

// Ordering key: fp32 values compare like these unsigned integers (finite values only).
`define FKEY(x) ((x[31]) ? ~(x) : ((x) | 32'h80000000))

module fp32_floor_int(input [31:0] x, output reg signed [31:0] n);  // |x| < 2^30
  wire [7:0] ex = x[30:23];
  wire [23:0] mant = {1'b1, x[22:0]};
  integer sh;
  reg [23:0] ip;
  reg frac;
  always @* begin
    if (ex == 0) n = 0;
    else if (ex < 127) n = x[31] ? -1 : 0;
    else begin
      sh = ex - 127;  // 0..
      if (sh >= 23) begin
        ip = mant;
        n = $signed({8'd0, mant}) <<< (sh - 23);
        frac = 0;
      end else begin
        ip = mant >> (23 - sh);
        frac = |(mant & ((24'd1 << (23 - sh)) - 1));
        n = $signed({8'd0, ip});
      end
      if (x[31]) n = -n - (frac ? 1 : 0);
    end
  end
endmodule

module int_to_fp32(input signed [31:0] n, output reg [31:0] y);  // exact for |n| < 2^24
  reg [31:0] a;
  integer p, i;
  always @* begin
    a = n[31] ? -n : n;
    if (a == 0) y = 0;
    else begin
      p = 0;
      for (i = 0; i < 32; i = i + 1) if (a[i]) p = i;
      y = {n[31], 8'(127 + p), 23'((a << (23 - p)) & 32'h7FFFFF)};
    end
  end
endmodule

// x * 2^n for x > 0 normal, with golden's subnormal rounding then flush
module fp32_ldexp(input [31:0] x, input signed [31:0] n, output [31:0] y);
  wire signed [11:0] e = $signed({4'd0, x[30:23]}) + n[11:0];
  wire [31:0] r;
  fp32_round rnd(.s(x[31]), .e(e), .m({1'b1, x[22:0], 3'b000}), .y(r));
  assign y = (x[30:23] == 0) ? 32'd0 : r;
endmodule

module fp32_exp(input [31:0] xin, output [31:0] y);
  `include "sfu_tables.vh"
  localparam [31:0] LO = 32'hc2ae0000, HI = 32'h42b00000;  // -87, 88
  wire [31:0] x = (`FKEY(xin) < `FKEY(LO)) ? LO : (`FKEY(xin) > `FKEY(HI)) ? HI : xin;
  wire [31:0] t, nf, nhi, nlo, x1, xr, f, f64, i64, r, p3, p2, p1, p0, q, tab;
  wire signed [31:0] n, fi;
  fp32_mul m0(.a(x), .b(LOG2E), .y(t));
  fp32_floor_int fl(.x(t), .n(n));
  int_to_fp32 cv(.n(n), .y(nf));
  fp32_mul m1(.a(nf), .b(LN2_HI), .y(nhi));
  fp32_mul m2(.a(nf), .b(LN2_LO), .y(nlo));
  fp32_add a0(.a(x), .b({~nhi[31], nhi[30:0]}), .y(x1));
  fp32_add a1(.a(x1), .b({~nlo[31], nlo[30:0]}), .y(xr));
  fp32_mul m3(.a(xr), .b(LOG2E), .y(f));
  fp32_mul m4(.a(f), .b(32'h42800000), .y(f64));  // * 64
  fp32_floor_int fl2(.x(f64), .n(fi));
  wire [5:0] idx = (fi < 0) ? 6'd0 : (fi > 63) ? 6'd63 : fi[5:0];
  wire [31:0] idxf;
  int_to_fp32 cv2(.n({26'd0, idx}), .y(idxf));
  fp32_mul m5(.a(idxf), .b(32'h3c800000), .y(i64));  // i / 64
  fp32_add a2(.a(f), .b({~i64[31], i64[30:0]}), .y(r));
  fp32_mul m6(.a(r), .b(C3), .y(p3));
  fp32_add a3(.a(C2), .b(p3), .y(p2));
  wire [31:0] p2r, p1r, pr;
  fp32_mul m7(.a(r), .b(p2), .y(p2r));
  fp32_add a4(.a(C1), .b(p2r), .y(p1));
  fp32_mul m8(.a(r), .b(p1), .y(p1r));
  fp32_add a5(.a(32'h3f800000), .b(p1r), .y(p0));
  assign tab = exp2_tab(idx);
  fp32_mul m9(.a(tab), .b(p0), .y(q));
  fp32_ldexp ld(.x(q), .n(n), .y(y));
endmodule

module fp32_rsqrt(input [31:0] x, output [31:0] y);  // x > 0
  `include "sfu_tables.vh"
  wire signed [31:0] e = $signed({24'd0, x[30:23]}) - 127;
  wire odd = e[0];
  wire [31:0] m1 = {9'b001111111, x[22:0]};  // mantissa in [1, 2)
  wire [31:0] m = odd ? {9'b010000000, x[22:0]} : m1;  // * 2 when the exponent is odd
  wire signed [31:0] ee = e - odd;
  wire [31:0] y0 = rsqrt_tab({odd, x[22:16]});
  wire [31:0] a0, b0, c0, d0, y1, a1, b1, c1, d1, y2;
  fp32_mul u0(.a(m), .b(y0), .y(a0));
  fp32_mul u1(.a(a0), .b(y0), .y(b0));
  fp32_mul u2(.a(b0), .b(32'h3f000000), .y(c0));
  fp32_add u3(.a(32'h3fc00000), .b({~c0[31], c0[30:0]}), .y(d0));
  fp32_mul u4(.a(y0), .b(d0), .y(y1));
  fp32_mul v0(.a(m), .b(y1), .y(a1));
  fp32_mul v1(.a(a1), .b(y1), .y(b1));
  fp32_mul v2(.a(b1), .b(32'h3f000000), .y(c1));
  fp32_add v3(.a(32'h3fc00000), .b({~c1[31], c1[30:0]}), .y(d1));
  fp32_mul v4(.a(y1), .b(d1), .y(y2));
  fp32_ldexp ld(.x(y2), .n(-(ee >>> 1)), .y(y));
endmodule

module fp32_recip(input [31:0] x, output [31:0] y);  // x != 0
  `include "sfu_tables.vh"
  wire signed [31:0] e = $signed({24'd0, x[30:23]}) - 127;
  wire [31:0] m = {9'b001111111, x[22:0]};
  wire [31:0] y0 = recip_tab(x[22:16]);
  wire [31:0] a0, b0, y1, a1, b1, y2, z;
  fp32_mul u0(.a(m), .b(y0), .y(a0));
  fp32_add u1(.a(32'h40000000), .b({~a0[31], a0[30:0]}), .y(b0));
  fp32_mul u2(.a(y0), .b(b0), .y(y1));
  fp32_mul v0(.a(m), .b(y1), .y(a1));
  fp32_add v1(.a(32'h40000000), .b({~a1[31], a1[30:0]}), .y(b1));
  fp32_mul v2(.a(y1), .b(b1), .y(y2));
  fp32_ldexp ld(.x(y2), .n(-e), .y(z));
  assign y = (x[30:23] == 0 || z[30:0] == 0) ? 32'd0 : {x[31] ^ z[31], z[30:0]};
endmodule

module fp32_log(input [31:0] x, output [31:0] y);  // x > 0
  `include "sfu_tables.vh"
  wire signed [31:0] e0 = $signed({24'd0, x[30:23]}) - 127;
  wire [31:0] m0 = {9'b001111111, x[22:0]};
  localparam [31:0] SQ2 = 32'h3fb504f3;  // 1.4142135
  wire big = `FKEY(m0) > `FKEY(SQ2);
  wire [31:0] m = big ? {9'b001111110, x[22:0]} : m0;  // * 0.5
  wire signed [31:0] e = e0 + big;
  wire [31:0] num, den, rden, s, s2, p1, p1b, p2, p2b, p3, p3b, p4, p4b, ef, el, sp, sp2;
  fp32_add a0(.a(m), .b(32'hbf800000), .y(num));
  fp32_add a1(.a(m), .b(32'h3f800000), .y(den));
  fp32_recip r0(.x(den), .y(rden));
  fp32_mul m1(.a(num), .b(rden), .y(s));
  fp32_mul m2(.a(s), .b(s), .y(s2));
  // p = 1/9; p = c + s2 * p for c in 1/7, 1/5, 1/3, 1
  fp32_mul q1(.a(s2), .b(32'h3de38e39), .y(p1));
  fp32_add q2(.a(32'h3e124925), .b(p1), .y(p1b));
  fp32_mul q3(.a(s2), .b(p1b), .y(p2));
  fp32_add q4(.a(32'h3e4ccccd), .b(p2), .y(p2b));
  fp32_mul q5(.a(s2), .b(p2b), .y(p3));
  fp32_add q6(.a(32'h3eaaaaab), .b(p3), .y(p3b));
  fp32_mul q7(.a(s2), .b(p3b), .y(p4));
  fp32_add q8(.a(32'h3f800000), .b(p4), .y(p4b));
  int_to_fp32 cv(.n(e), .y(ef));
  fp32_mul m3(.a(ef), .b(LN2), .y(el));
  fp32_mul m4(.a(s), .b(p4b), .y(sp));
  fp32_mul m5(.a(32'h40000000), .b(sp), .y(sp2));
  fp32_add a2(.a(el), .b(sp2), .y(y));
endmodule

module fp32_sigmoid(input [31:0] x, output [31:0] y);
  wire [31:0] e, d;
  fp32_exp ex(.xin({~x[31], x[30:0]}), .y(e));
  fp32_add ad(.a(32'h3f800000), .b(e), .y(d));
  fp32_recip rc(.x(d), .y(y));
endmodule

module fp32_silu(input [31:0] x, output [31:0] y);
  wire [31:0] s;
  fp32_sigmoid sg(.x(x), .y(s));
  fp32_mul mu(.a(x), .b(s), .y(y));
endmodule

module fp32_softplus(input [31:0] x, output [31:0] y);
  localparam [31:0] T20 = 32'h41a00000;
  wire gt = `FKEY(x) > `FKEY(T20);
  wire [31:0] xc = gt ? T20 : x;
  wire [31:0] e, d, l;
  fp32_exp ex(.xin(xc), .y(e));
  fp32_add ad(.a(32'h3f800000), .b(e), .y(d));
  fp32_log lg(.x(d), .y(l));
  assign y = gt ? x : l;
endmodule

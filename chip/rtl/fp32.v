// IEEE-754 binary32 add and multiply, round-to-nearest-even, subnormal inputs read as zero and
// subnormal results flushed to +0 (any zero result is +0). Matches golden.add / golden.mul.
// Combinational; the datapath wraps them in pipeline registers.

// Round a positive value to fp32. `e` is the biased exponent the value would have if `m` were
// normalised with its leading 1 at bit 26 (m[26] = hidden bit, m[25:3] = fraction, m[2:0] =
// guard, round, sticky). Handles overflow to infinity and underflow (rounded on the subnormal grid,
// then flushed to +0 unless rounding reaches the smallest normal).
module fp32_round(input s, input signed [11:0] e, input [26:0] m, output reg [31:0] y);
  reg [26:0] mm;
  reg signed [11:0] ee;
  reg [24:0] r;  // rounded significand incl. possible carry
  reg sticky;
  integer sh;
  always @* begin
    mm = m;
    ee = e;
    if (ee < 1) begin  // below the normal range: shift right onto the subnormal grid
      sh = 1 - ee;
      if (sh > 26) begin
        sticky = |mm;
        mm = 0;
      end else begin
        sticky = |(mm & ((27'd1 << sh) - 1));
        mm = mm >> sh;
      end
      mm[0] = mm[0] | sticky;
      ee = 0;
    end
    // round to nearest even on bits [2:0]
    r = {1'b0, mm[26:3]};
    if (mm[2] && (mm[1] || mm[0] || mm[3])) r = r + 1;
    if (ee == 0) begin
      // subnormal before rounding: it is normal only if rounding carried into the hidden bit
      if (r[23]) y = {1'b0, 8'd1, r[22:0]} | {s, 31'd0};
      else y = 32'd0;
    end else begin
      if (r[24]) begin  // carry out: 1.111.. rounded up to 10.000..
        r = r >> 1;
        ee = ee + 1;
      end
      if (ee >= 255) y = {s, 8'hFF, 23'd0};
      else y = {s, ee[7:0], r[22:0]};
    end
  end
endmodule

module fp32_mul(input [31:0] a, input [31:0] b, output [31:0] y);
  wire sa = a[31], sb = b[31];
  wire [7:0] ea = a[30:23], eb = b[30:23];
  wire za = (ea == 0), zb = (eb == 0);
  wire [47:0] p = {1'b1, a[22:0]} * {1'b1, b[22:0]};  // in [2^46, 2^48)
  wire top = p[47];
  // normalise so the hidden bit is at bit 26 of a 27-bit value, with sticky in bit 0
  wire [26:0] m = top ? {p[47:22], |p[21:0]} : {p[46:21], |p[20:0]};
  wire signed [11:0] e = $signed({4'd0, ea}) + $signed({4'd0, eb}) - 12'sd127 + (top ? 12'sd1 : 12'sd0);
  wire [31:0] r;
  fp32_round rnd(.s(sa ^ sb), .e(e), .m(m), .y(r));
  assign y = (za || zb) ? 32'd0 : r;
endmodule

module fp32_add(input [31:0] a, input [31:0] b, output reg [31:0] y);
  wire [7:0] ea = a[30:23], eb = b[30:23];
  wire za = (ea == 0), zb = (eb == 0);
  // order so that |x| >= |w|
  wire swap = {eb, b[22:0]} > {ea, a[22:0]};
  wire [31:0] x = swap ? b : a, w = swap ? a : b;
  wire [7:0] ex = x[30:23], ew = w[30:23];
  wire [7:0] d = ex - ew;
  // significands with 3 extra low bits (guard, round, sticky) and one headroom bit
  wire [27:0] mx = {1'b0, 1'b1, x[22:0], 3'b000};
  wire [27:0] mw0 = {1'b0, 1'b1, w[22:0], 3'b000};
  reg [27:0] mw, sum;
  reg sticky;
  integer lz, i;
  reg signed [11:0] e;
  reg [26:0] m;
  wire [31:0] r;
  fp32_round rnd(.s(x[31]), .e(e), .m(m), .y(r));
  always @* begin
    if (d > 27) begin
      sticky = 1'b1;
      mw = 0;
    end else begin
      sticky = |(mw0 & ((28'd1 << d) - 1));
      mw = mw0 >> d;
    end
    mw[0] = mw[0] | sticky;
    sum = (x[31] == w[31]) ? mx + mw : mx - mw;
    e = 0;
    m = 0;
    if (sum[27]) begin  // carry: shift right one, keep sticky
      m = {sum[27:2], sum[1] | sum[0]};
      e = $signed({4'd0, ex}) + 12'sd1;
    end else begin
      lz = 0;
      for (i = 26; i >= 0; i = i - 1)
        if (sum[i] && lz == 0) lz = 27 - i;  // position of the leading one
      // lz = 1 means the leading one is already at bit 26
      m = sum[26:0] << (lz - 1);
      e = $signed({4'd0, ex}) - (lz - 1);
    end
  end
  always @* begin
    if (za && zb) y = 32'd0;
    else if (zb) y = a;
    else if (za) y = b;
    else if (sum == 0) y = 32'd0;
    else y = r;
  end
endmodule

// Weightchip sequencer, wide version: runs the per-token program (isa.py / export.py).
//   - elementwise ops: VW elements per cycle along the innermost loop (special functions SW per cycle)
//   - tree sums: VW-wide balanced block trees streamed into a binary-counter stack (== golden order);
//     rows of a power-of-two length <= VW that are contiguous are summed VW/n0 rows per cycle
//   - matrix products: activation max/quantise VW per cycle, mv_core with RB rows x K columns per cycle
//   - DeltaNet and attention through their engines; embedding lookup; head with argmax
// Bit-exact with isa.Machine. Parameters RB, K, VW, SW come from params.vh.
`define FKEY(x) ((x[31]) ? ~(x) : ((x) | 32'h80000000))

module fp32_rne_int8(input [31:0] x, output reg signed [7:0] q);  // clamp(rint(x), -127, 127)
  integer e;
  reg [63:0] mant, ip, rem, half;
  reg signed [63:0] v;
  always @* begin
    e = x[30:23] - 127;
    mant = {40'd0, 1'b1, x[22:0]};
    if (x[30:23] == 0 || e < -1) v = 0;
    else if (e >= 23) v = 1000;
    else begin
      ip = mant >> (23 - e);
      rem = mant & ((64'd1 << (23 - e)) - 1);
      half = 64'd1 << (22 - e);
      if (rem > half || (rem == half && ip[0])) ip = ip + 1;
      v = $signed(ip);
    end
    if (x[31]) v = -v;
    q = (v > 127) ? 8'sd127 : (v < -127) ? -8'sd127 : v[7:0];
  end
endmodule

// Balanced adjacent-pair tree over N = 2^L inputs; all level outputs exposed (level l: N >> l nodes).
module tree_levels #(parameter L = 6) (input [32 * (1 << L) - 1:0] x, output [32 * (2 << L) - 1:0] nodes);
  // nodes packs level 0 (the inputs) .. level L (the root), level l starting at node index (2^(L+1) - 2^(L+1-l))
  assign nodes[32 * (1 << L) - 1:0] = x;
  genvar l, i;
  generate for (l = 1; l <= L; l = l + 1) begin : lv
    localparam N = (1 << L) >> l, IN = (2 << L) - (2 << L >> (l - 1)), OUT = (2 << L) - (2 << L >> l);
    for (i = 0; i < N; i = i + 1) begin : ad
      fp32_add a(.a(nodes[32 * (IN + 2 * i) +: 32]), .b(nodes[32 * (IN + 2 * i + 1) +: 32]), .y(nodes[32 * (OUT + i) +: 32]));
    end
  end endgenerate
endmodule

module chip_top(input clk, input rst, input start, input [31:0] token, output reg busy,
                output reg [31:0] argmax, output reg [31:0] pos);
  `include "params.vh"
  localparam LVW = $clog2(VW);
  reg [1023:0] imem [0:NINS - 1];
  reg [31:0] mem [0:MEMW - 1];
  reg [4 * RB - 1:0] codes [0:NCODE - 1];
  reg [16 * RB - 1:0] scales [0:NSCALE - 1];
  reg [127:0] mtab [0:NMAT - 1];
  initial begin
    $readmemh("imem.hex", imem);
    $readmemh("mem.hex", mem);
    $readmemh("codes.hex", codes);
    $readmemh("scales.hex", scales);
    $readmemh("mtab.hex", mtab);
  end

  // ---------------------------------------------------------------- instruction decode
  reg [31:0] pc;
  wire [1023:0] I = imem[pc];
  wire [4:0] op = I[4:0];
  wire [3:0] tf = I[8:5];
  wire [31:0] N0 = tf[0] ? pos + 1 : I[32:9], N1 = tf[1] ? pos + 1 : I[56:33];
  wire [31:0] N2 = tf[2] ? pos + 1 : I[80:57], N3 = tf[3] ? pos + 1 : I[104:81];
  wire [15:0] mid = I[120:105];
  localparam OD = 121, OA = 313, OB = 505, OC = 697;
  localparam NOP = 0, ADD = 1, SUB = 2, MUL = 3, NEG = 4, EXP = 5, RSQRT = 6, RECIP = 7, SIGMOID = 8,
             SILU = 9, SOFTPLUS = 10, TSUM = 11, MAX = 12, COPY = 13, MV = 14, EMBED = 15, HEAD = 16, END = 17,
             DELTA = 18, ATTN = 19;
  localparam S_IDLE = 0, S_FETCH = 1, S_EW = 2, S_RED = 3, S_CARRY = 4, S_FIN = 5, S_MAXABS = 6,
             S_QUANT = 7, S_FEED = 8, S_WAIT = 9, S_WB = 10, S_ZERO = 11, S_EMB = 12, S_DELTA = 13, S_ATTN = 14,
             S_PACK = 15;
  reg [4:0] st;

  reg [31:0] i0, i1, i2, i3;
  function [31:0] addr(input [191:0] o, input [31:0] j3, j2, j1, j0, input [31:0] p);
    addr = o[31:0] + p * o[63:32] + j0 * o[95:64] + j1 * o[127:96] + j2 * o[159:128] + j3 * o[191:160];
  endfunction
  wire [191:0] OPD = I[OD +: 192], OPA = I[OA +: 192], OPB = I[OB +: 192], OPC = I[OC +: 192];
  wire [31:0] sD0 = OPD[95:64], sA0 = OPA[95:64], sB0 = OPB[95:64], sA1 = OPA[127:96], sD1 = OPD[127:96];
  wire [31:0] ad = addr(OPD, i3, i2, i1, i0, pos), aa = addr(OPA, i3, i2, i1, i0, pos), ab = addr(OPB, i3, i2, i1, i0, pos);
  wire [31:0] adr = addr(OPD, i3, i2, i1, 0, pos);  // reduction destination
  wire sfu_op = (op == EXP || op == RSQRT || op == RECIP || op == SIGMOID || op == SILU || op == SOFTPLUS);
  wire [31:0] rem0 = N0 - i0;
  wire [31:0] lanes = sfu_op ? ((rem0 < SW) ? rem0 : SW) : ((rem0 < VW) ? rem0 : VW);

  reg [32 * VW - 1:0] la, lb;  // lane operands (gathered below)

  // ---------------------------------------------------------------- lane arithmetic
  wire [32 * VW - 1:0] l_add, l_sub, l_mul, l_res;
  wire [32 * SW - 1:0] l_exp, l_rsq, l_rcp, l_sig, l_silu, l_sp;
  genvar g;
  generate for (g = 0; g < VW; g = g + 1) begin : vl
    wire [31:0] a = la[32 * g +: 32], b = lb[32 * g +: 32];
    fp32_add u_add(.a(a), .b(b), .y(l_add[32 * g +: 32]));
    fp32_add u_sub(.a(a), .b({~b[31], b[30:0]}), .y(l_sub[32 * g +: 32]));
    fp32_mul u_mul(.a(a), .b(b), .y(l_mul[32 * g +: 32]));
    reg [31:0] r;
    always @* case (op)
      ADD: r = l_add[32 * g +: 32]; SUB: r = l_sub[32 * g +: 32]; MUL: r = l_mul[32 * g +: 32];
      NEG: r = {~a[31], a[30:0]};
      EXP: r = (g < SW) ? l_exp[32 * g +: 32] : 32'd0; RSQRT: r = (g < SW) ? l_rsq[32 * g +: 32] : 32'd0;
      RECIP: r = (g < SW) ? l_rcp[32 * g +: 32] : 32'd0; SIGMOID: r = (g < SW) ? l_sig[32 * g +: 32] : 32'd0;
      SILU: r = (g < SW) ? l_silu[32 * g +: 32] : 32'd0; SOFTPLUS: r = (g < SW) ? l_sp[32 * g +: 32] : 32'd0;
      default: r = a;
    endcase
    assign l_res[32 * g +: 32] = r;
  end
  for (g = 0; g < SW; g = g + 1) begin : sl
    wire [31:0] a = la[32 * g +: 32];
    fp32_exp u_exp(.xin(a), .y(l_exp[32 * g +: 32]));
    fp32_rsqrt u_rsq(.x(a), .y(l_rsq[32 * g +: 32]));
    fp32_recip u_rcp(.x(a), .y(l_rcp[32 * g +: 32]));
    fp32_sigmoid u_sig(.x(a), .y(l_sig[32 * g +: 32]));
    fp32_silu u_silu(.x(a), .y(l_silu[32 * g +: 32]));
    fp32_softplus u_sp(.x(a), .y(l_sp[32 * g +: 32]));
  end endgenerate

  // block tree over the VW lanes (lanes >= `lanes` are zero) and its level outputs
  wire [32 * (2 * VW) - 1:0] tnodes;
  tree_levels #(.L(LVW)) u_bt(.x(la), .nodes(tnodes));
  wire [31:0] block_sum = tnodes[32 * (2 * VW - 2) +: 32];
  reg [31:0] block_max;
  integer mw;
  always @* begin
    block_max = la[31:0];
    for (mw = 1; mw < VW; mw = mw + 1)
      if (mw < lanes && `FKEY(la[32 * mw +: 32]) > `FKEY(block_max)) block_max = la[32 * mw +: 32];
  end

  // packed short rows: n0 = 2^p <= VW contiguous elements per row, VW / n0 rows per cycle
  wire pow2_n0 = (N0 != 0) && ((N0 & (N0 - 1)) == 0);
  wire packable = (op == TSUM) && pow2_n0 && (N0 <= VW) && (N0 > 1) && (sA0 == 1) && (sA1 == N0);
  reg [5:0] lg_n0;
  integer lq;
  always @* begin lg_n0 = 0; for (lq = 0; lq < 16; lq = lq + 1) if (N0 == (1 << lq)) lg_n0 = lq; end
  wire [31:0] rows_left = N1 - i1;
  wire [31:0] pk_rows = ((VW >> lg_n0) < rows_left) ? (VW >> lg_n0) : rows_left;
  wire [31:0] pk_n = pk_rows << lg_n0;
  wire [31:0] lvl_base = (2 * VW) - ((2 * VW) >> lg_n0);  // first node index of level lg_n0

  // tree-sum stack for block sums (binary counter == golden.tree_sum with zero padding)
  reg [31:0] stk [0:15];
  reg [15:0] vld;
  reg [31:0] carry;
  reg cv;
  reg [4:0] lvl;
  wire [31:0] stk_sum;
  fp32_add u_tree(.a(stk[lvl]), .b(carry), .y(stk_sum));
  reg [31:0] rmax;

  // ---------------------------------------------------------------- matrix path
  wire [127:0] mt = mtab[mid];
  wire [31:0] mrows = mt[31:0], mcols = mt[63:32], mcb = mt[95:64], msb = mt[127:96];
  reg [31:0] mx, rb, j;
  reg [7:0] xqbuf [0:4095];
  wire [31:0] inv, inv0, sx;
  fp32_recip u_mr(.x(mx), .y(inv0));
  fp32_mul u_m1(.a(32'h42fe0000), .b(inv0), .y(inv));  // 127 * (1/mx)
  fp32_mul u_m2(.a(mx), .b(32'h3c010204), .y(sx));     // mx * fp32(1/127)
  wire [8 * VW - 1:0] q_new;
  generate for (g = 0; g < VW; g = g + 1) begin : ql
    wire [31:0] xs;
    fp32_mul u_m3(.a(la[32 * g +: 32]), .b(inv), .y(xs));
    fp32_rne_int8 u_q(.x(xs), .q(q_new[8 * g +: 8]));
  end endgenerate
  reg [31:0] lmax;  // max |x| over this cycle's lanes
  integer xw;
  always @* begin
    lmax = 0;
    for (xw = 0; xw < VW; xw = xw + 1) if ({1'b0, la[32 * xw + 30 -: 31]} > lmax) lmax = {1'b0, la[32 * xw + 30 -: 31]};
  end
  reg cvalid, cfirst, crst;
  reg [8 * K - 1:0] cxq;
  wire [15:0] caddr;
  wire cdone;
  wire [RB * 32 - 1:0] cy;
  reg [4 * RB * K - 1:0] cword;
  integer ck;
  always @* begin
    cword = 0;
    if (st == S_FEED || st == S_WAIT)
      for (ck = 0; ck < K; ck = ck + 1) cword[4 * RB * ck +: 4 * RB] = codes[mcb + rb * mcols + caddr + ck];
  end
  wire [16 * RB - 1:0] sword = scales[msb + rb * (mcols >> 5) + (caddr >> 5)];
  mv_core #(.R(RB), .K(K)) core(.clk(clk), .rst(crst), .C(mcols[15:0]), .valid(cvalid), .first(cfirst), .xq(cxq),
                                .sx(sx), .caddr(caddr), .cword(cword), .sword(sword), .done(cdone), .y(cy));
  reg [31:0] bestv;

  // embedding: dequantised head row `token`
  wire [31:0] hrb = token / RB;
  wire [31:0] hlane = token % RB;
  wire [4 * RB - 1:0] ecw = codes[mcb + hrb * 1024 + j];
  wire [16 * RB - 1:0] esw = scales[msb + hrb * 32 + (j >> 5)];
  wire [3:0] ecode = ecw[4 * hlane +: 4];
  wire [31:0] ecf, eval_;
  int_to_fp32 u_ec(.n(ecode[3] ? -$signed({29'd0, ecode[2:0]}) : $signed({29'd0, ecode[2:0]})), .y(ecf));
  fp32_mul u_em(.a(ecf), .b({esw[16 * hlane +: 16], 16'd0}), .y(eval_));

  // ---------------------------------------------------------------- fast engines
  reg ewait;
  reg [4:0] eh;
  reg dstart, astart;
  wire [31:0] dbase_s = OPC[31:0] + eh * 16384;
  wire [6:0] di;
  wire dwe, ddone;
  wire [4095:0] drow_out, d_o;
  reg [4095:0] dk, dq, dv, drow;
  wire [31:0] akb = OPB[31:0] + eh[4:2] * (TMAX * 256), avb = OPC[31:0] + eh[4:2] * (TMAX * 256);
  wire [15:0] at;
  wire adone;
  reg [8191:0] aq, akrow, avrow;
  wire [8191:0] a_o;
  integer gj;
  always @* begin
    dq = 0; dk = 0; dv = 0; drow = 0; aq = 0; akrow = 0; avrow = 0;
    if (st == S_DELTA) for (gj = 0; gj < 128; gj = gj + 1) begin
      dq[32 * gj +: 32] = mem[OPA[31:0] + eh * 128 + gj];
      dk[32 * gj +: 32] = mem[OPA[31:0] + 2048 + eh * 128 + gj];
      dv[32 * gj +: 32] = mem[OPA[31:0] + 4096 + eh * 128 + gj];
      drow[32 * gj +: 32] = mem[dbase_s + di * 128 + gj];
    end
    if (st == S_ATTN) for (gj = 0; gj < 256; gj = gj + 1) begin
      aq[32 * gj +: 32] = mem[OPA[31:0] + eh * 256 + gj];
      akrow[32 * gj +: 32] = mem[akb + at * 256 + gj];
      avrow[32 * gj +: 32] = mem[avb + at * 256 + gj];
    end
  end
  delta_engine u_delta(.clk(clk), .rst(rst), .start(dstart), .decay(mem[OPB[31:0] + 16 + eh]), .beta(mem[OPB[31:0] + eh]),
                       .k(dk), .q(dq), .v(dv), .done(ddone), .o(d_o), .i(di), .row_in(drow), .row_we(dwe), .row_out(drow_out));
  attn_engine #(.TMAX(TMAX)) u_attn(.clk(clk), .rst(rst), .start(astart), .T(pos[15:0] + 16'd1), .q(aq), .done(adone),
                       .out(a_o), .t(at), .krow(akrow), .vrow(avrow));

  // ---------------------------------------------------------------- lane operand gathers
  integer gw;
  always @* begin
    la = 0; lb = 0;
    if (st == S_EW || st == S_RED || st == S_PACK || st == S_MAXABS || st == S_QUANT)
      for (gw = 0; gw < VW; gw = gw + 1) begin
        if (st == S_MAXABS || st == S_QUANT) la[32 * gw +: 32] = (j + gw < mcols) ? mem[OPA[31:0] + j + gw] : 32'd0;
        else if (st == S_PACK) la[32 * gw +: 32] = (gw < pk_n) ? mem[aa + gw] : 32'd0;
        else if (gw < lanes) begin
          la[32 * gw +: 32] = mem[aa + gw * sA0];
          lb[32 * gw +: 32] = mem[ab + gw * sB0];
        end
      end
  end

  // ---------------------------------------------------------------- control
  wire last1 = (i1 + 1 >= N1), last2 = (i2 + 1 >= N2), last3 = (i3 + 1 >= N3);
  wire last0 = (i0 + lanes >= N0);
  wire lastouter = last1 && last2 && last3;
  task next_outer;
    begin
      i0 <= 0;
      if (!last1) i1 <= i1 + 1;
      else begin
        i1 <= 0;
        if (!last2) i2 <= i2 + 1;
        else begin i2 <= 0; i3 <= i3 + 1; end
      end
    end
  endtask
  integer w;
  reg [31:0] bv, ba;

  always @(posedge clk) begin
    crst <= 0; dstart <= 0; astart <= 0;
    if (rst) begin
      st <= S_IDLE; busy <= 0; pos <= 0; pc <= 0; cvalid <= 0; crst <= 1;
    end else case (st)
      S_IDLE: if (start) begin busy <= 1; pc <= 0; st <= S_FETCH; end
      S_FETCH: begin
        i0 <= 0; i1 <= 0; i2 <= 0; i3 <= 0; j <= 0; rb <= 0; mx <= 0; vld <= 0; cv <= 0; lvl <= 0;
        case (op)
          END: begin busy <= 0; pos <= pos + 1; st <= S_IDLE; end
          NOP: pc <= pc + 1;
          TSUM: st <= packable ? S_PACK : S_RED;
          MAX: st <= S_RED;
          MV, HEAD: begin st <= S_MAXABS; bestv <= 0; argmax <= 0; end
          EMBED: st <= S_EMB;
          DELTA: begin st <= S_DELTA; eh <= 0; ewait <= 0; end
          ATTN: begin st <= S_ATTN; eh <= 0; ewait <= 0; end
          default: st <= S_EW;
        endcase
      end
      S_EW: begin
        for (w = 0; w < VW; w = w + 1) if (w < lanes) mem[ad + w * sD0] <= l_res[32 * w +: 32];
        if (last0 && lastouter) begin pc <= pc + 1; st <= S_FETCH; end
        else if (!last0) i0 <= i0 + lanes;
        else next_outer();
      end
      S_PACK: begin  // pk_rows whole rows per cycle; row r's sum is tree node lvl_base + r
        for (w = 0; w < VW; w = w + 1)
          if (w < pk_rows) mem[adr + w * sD1] <= tnodes[32 * (lvl_base + w) +: 32];
        if (i1 + pk_rows >= N1) begin
          i1 <= 0;
          if (last2 && last3) begin pc <= pc + 1; st <= S_FETCH; end
          else if (!last2) i2 <= i2 + 1;
          else begin i2 <= 0; i3 <= i3 + 1; end
        end else i1 <= i1 + pk_rows;
      end
      S_RED: begin
        if (op == MAX) begin
          if (last0) begin
            mem[adr] <= (i0 == 0 || `FKEY(block_max) > `FKEY(rmax)) ? block_max : rmax;
            if (lastouter) begin pc <= pc + 1; st <= S_FETCH; end else next_outer();
          end else begin
            rmax <= (i0 == 0 || `FKEY(block_max) > `FKEY(rmax)) ? block_max : rmax;
            i0 <= i0 + lanes;
          end
        end else begin
          carry <= block_sum; lvl <= 0; st <= S_CARRY;
        end
      end
      S_CARRY: begin  // push a block sum, merging with full levels
        if (vld[lvl]) begin
          carry <= stk_sum; vld[lvl] <= 0; lvl <= lvl + 1;
        end else begin
          stk[lvl] <= carry; vld[lvl] <= 1;
          if (last0) begin lvl <= 0; cv <= 0; st <= S_FIN; end
          else begin i0 <= i0 + lanes; st <= S_RED; end
        end
      end
      S_FIN: begin  // fold the stack upward; missing partners are zero padding
        if ((vld >> lvl) == 0) begin
          mem[adr] <= cv ? carry : 32'd0;
          vld <= 0;
          if (lastouter) begin pc <= pc + 1; st <= S_FETCH; end
          else begin next_outer(); st <= S_RED; end
        end else begin
          if (vld[lvl]) begin
            carry <= cv ? stk_sum : stk[lvl];
            cv <= 1;
          end
          lvl <= lvl + 1;
        end
      end
      S_MAXABS: begin
        if (lmax > mx) mx <= lmax;
        if (j + VW >= mcols) begin j <= 0; st <= S_QUANT; end else j <= j + VW;
      end
      S_QUANT: begin
        if (mx == 0) begin j <= 0; st <= S_ZERO; end
        else begin
          for (w = 0; w < VW; w = w + 1) if (j + w < mcols) xqbuf[j + w] <= q_new[8 * w +: 8];
          if (j + VW >= mcols) begin j <= 0; rb <= 0; st <= S_FEED; end else j <= j + VW;
        end
      end
      S_FEED: begin
        cvalid <= 1; cfirst <= (j == 0);
        for (w = 0; w < K; w = w + 1) cxq[8 * w +: 8] <= xqbuf[j + w];
        if (j + K >= mcols) begin j <= 0; st <= S_WAIT; end else j <= j + K;
      end
      S_WAIT: begin
        cvalid <= 0;
        if (cdone) begin j <= 0; st <= S_WB; end
      end
      S_WB: begin
        bv = bestv; ba = argmax;
        for (w = 0; w < RB; w = w + 1)
          if (rb * RB + w < mrows) begin
            mem[OPD[31:0] + rb * RB + w] <= cy[32 * w +: 32];
            if (op == HEAD && (rb * RB + w == 0 || `FKEY(cy[32 * w +: 32]) > `FKEY(bv))) begin
              bv = cy[32 * w +: 32]; ba = rb * RB + w;
            end
          end
        bestv <= bv; argmax <= ba;
        j <= 0;
        if ((rb + 1) * RB >= mrows) begin pc <= pc + 1; st <= S_FETCH; end
        else begin rb <= rb + 1; st <= S_FEED; end
      end
      S_ZERO: begin
        mem[OPD[31:0] + j] <= 0;
        if (j + 1 == mrows) begin pc <= pc + 1; st <= S_FETCH; end else j <= j + 1;
      end
      S_EMB: begin
        mem[OPD[31:0] + j] <= eval_;
        if (j == 1023) begin pc <= pc + 1; st <= S_FETCH; end else j <= j + 1;
      end
      S_DELTA: begin
        if (dwe) for (w = 0; w < 128; w = w + 1) mem[dbase_s + di * 128 + w] <= drow_out[32 * w +: 32];
        if (!ewait) begin dstart <= 1; ewait <= 1; end
        else if (ddone) begin
          for (w = 0; w < 128; w = w + 1) mem[OPD[31:0] + eh * 128 + w] <= d_o[32 * w +: 32];
          ewait <= 0;
          if (eh == 15) begin pc <= pc + 1; st <= S_FETCH; end else eh <= eh + 1;
        end
      end
      S_ATTN: begin
        if (!ewait) begin astart <= 1; ewait <= 1; end
        else if (adone) begin
          for (w = 0; w < 256; w = w + 1) mem[OPD[31:0] + eh * 256 + w] <= a_o[32 * w +: 32];
          ewait <= 0;
          if (eh == 7) begin pc <= pc + 1; st <= S_FETCH; end else eh <= eh + 1;
        end
      end
    endcase
  end
endmodule

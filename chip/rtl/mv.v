// Matrix-vector block: golden.Matrix.__call__ for R rows of one matrix over all C columns.
//
// Weights: CODES ROM word c = 4-bit codes {sign, |w|} of all R rows for column c.
//          SCALES ROM word g = bf16 scales of all R rows for group g (columns 32g .. 32g+31).
// Input:   xq streamed one int8 per cycle (valid, first = column 0); sx = fp32 vector scale,
//          held steady until done.
// Lanes:   each row sums its group exactly in integers from the shared products x*1..7.
//          At each group end the R sums are latched; one shared fp32 unit per 32 rows then does
//          acc = acc + float(sum) * scale, one row per cycle, groups in order (as in golden).
//          After the last group the same units do acc = acc * sx. `done` pulses when y is final.
// Timing:  C + 64 + 2 cycles from the first column to done.
module mv_block #(parameter R = 64, parameter C = 1024, parameter CODES = "codes.hex",
                  parameter SCALES = "scales.hex") (
  input clk, input rst,
  input valid, input first, input signed [7:0] xq,
  input [31:0] sx,
  output reg done,
  output [R * 32 - 1:0] y
);
  localparam G = C / 32, AW = $clog2(C), NU = (R + 31) / 32;
  reg [4 * R - 1:0] codes [0:C - 1];
  reg [16 * R - 1:0] scales [0:G - 1];
  initial begin
    $readmemh(CODES, codes);
    $readmemh(SCALES, scales);
  end

  // ---- stage 1: weight column read, shared products, control
  reg [AW - 1:0] c;
  wire [AW - 1:0] addr = first ? {AW{1'b0}} : c;
  always @(posedge clk) if (valid) c <= addr + 1'b1;
  reg [4 * R - 1:0] wcol;
  reg [16 * R - 1:0] gscale;
  reg signed [11:0] p1, p2, p3, p4, p5, p6, p7;
  reg v1, gstart1, gend1, last1, g0_1;
  always @(posedge clk) begin
    wcol <= codes[addr];
    gscale <= scales[addr >> 5];
    p1 <= xq; p2 <= xq <<< 1; p3 <= xq + (xq <<< 1); p4 <= xq <<< 2;
    p5 <= xq + (xq <<< 2); p6 <= (xq + (xq <<< 1)) <<< 1; p7 <= (xq <<< 3) - xq;
    v1 <= valid;
    gstart1 <= valid & (addr[4:0] == 5'd0);
    gend1 <= valid & (addr[4:0] == 5'd31);
    last1 <= valid & (addr == C - 1);
    g0_1 <= (addr >> 5) == 0;
  end

  // ---- stage 2: lanes
  reg signed [15:0] part [0:R - 1];
  reg signed [15:0] held [0:R - 1];
  reg [15:0] hscale [0:R - 1];
  genvar r;
  generate for (r = 0; r < R; r = r + 1) begin : lane
    wire [3:0] code = wcol[4 * r + 3:4 * r];
    reg signed [11:0] sel;
    always @* case (code[2:0])
      3'd1: sel = p1; 3'd2: sel = p2; 3'd3: sel = p3; 3'd4: sel = p4;
      3'd5: sel = p5; 3'd6: sel = p6; 3'd7: sel = p7; default: sel = 12'sd0;
    endcase
    wire signed [15:0] base = gstart1 ? 16'sd0 : part[r];
    wire signed [15:0] nxt = code[3] ? base - sel : base + sel;
    always @(posedge clk) if (v1) begin
      part[r] <= nxt;
      if (gend1) begin
        held[r] <= nxt;
        hscale[r] <= gscale[16 * r + 15:16 * r];
      end
    end
  end endgenerate

  // ---- shared fp32 units (one per 32 rows), one row per cycle
  reg [31:0] acc [0:R - 1];
  reg [5:0] k;
  reg busy, mode_scale, fold_first, fold_last;
  genvar u;
  generate for (u = 0; u < NU; u = u + 1) begin : fpu
    wire [31:0] row = u * 32 + k[4:0];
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
      if (v1 && gend1) begin  // a group just finished: fold it in over the next 32 cycles
        k <= 0; busy <= 1; mode_scale <= 0; fold_first <= g0_1; fold_last <= last1;
      end else if (busy) begin
        if (k == 31) begin
          k <= 0;
          if (fold_last && !mode_scale) mode_scale <= 1;  // then the final acc *= sx pass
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

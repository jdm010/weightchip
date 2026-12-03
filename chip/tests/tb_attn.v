module tb;
  reg clk = 0, rst = 1, start = 0; reg [15:0] T; reg [8191:0] q, oexp, w;
  wire done; wire [8191:0] out;
  reg [8191:0] K [0:63]; reg [8191:0] V [0:63]; wire [15:0] tt;
  attn_engine #(.TMAX(64)) dut(.clk(clk), .rst(rst), .start(start), .T(T), .q(q), .done(done), .out(out),
                               .t(tt), .krow(K[tt]), .vrow(V[tt]));
  always #1 clk = ~clk;
  integer fd, h, t, errs, cyc, rr, d;
  initial begin
    fd = $fopen("attn.hex", "r"); errs = 0;
    rr = $fscanf(fd, "%h\n", T);
    @(negedge clk); rst = 0;
    for (h = 0; h < 8; h = h + 1) begin
      rr = $fscanf(fd, "%h\n", q); rr = $fscanf(fd, "%h\n", oexp);
      for (t = 0; t < T; t = t + 1) begin rr = $fscanf(fd, "%h\n", w); K[t] = w; end
      for (t = 0; t < T; t = t + 1) begin rr = $fscanf(fd, "%h\n", w); V[t] = w; end
      start = 1; @(negedge clk); start = 0; cyc = 1;
      while (!done) begin @(negedge clk); cyc = cyc + 1; end
      if (out !== oexp) begin
        errs = errs + 1;
        for (d = 0; d < 256; d = d + 1) if (out[32*d +: 32] !== oexp[32*d +: 32] && errs < 2) $display("head %0d d %0d got %h want %h", h, d, out[32*d +: 32], oexp[32*d +: 32]);
      end
    end
    $display("ATTN T=%0d HEADS 8 MISMATCH %0d CYCLES_PER_HEAD %0d", T, errs, cyc);
    $finish;
  end
endmodule

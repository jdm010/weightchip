module tb;
  reg clk = 0, rst = 1, start = 0; reg [31:0] decay, beta;
  reg [4095:0] k, q, v, oexp; wire done; wire [4095:0] o;
  reg [4095:0] S [0:127];
  wire [6:0] ri; wire we; wire [4095:0] rout;
  delta_engine dut(.clk(clk), .rst(rst), .start(start), .decay(decay), .beta(beta), .k(k), .q(q), .v(v), .done(done), .o(o),
                   .i(ri), .row_in(S[ri]), .row_we(we), .row_out(rout));
  always @(posedge clk) if (we) S[ri] <= rout;
  always #1 clk = ~clk;
  integer fd, h, r, e1, e2, cyc, rr;
  reg [4095:0] w;
  reg [63:0] db;
  reg [4095:0] Sexp [0:127];
  initial begin
    fd = $fopen("delta.hex", "r"); e1 = 0; e2 = 0;
    @(negedge clk); rst = 0;
    for (h = 0; h < 16; h = h + 1) begin
      rr = $fscanf(fd, "%h\n", db); decay = db[63:32]; beta = db[31:0];
      rr = $fscanf(fd, "%h\n", k); rr = $fscanf(fd, "%h\n", q); rr = $fscanf(fd, "%h\n", v); rr = $fscanf(fd, "%h\n", oexp);
      for (r = 0; r < 128; r = r + 1) begin rr = $fscanf(fd, "%h\n", w); S[r] = w; end
      for (r = 0; r < 128; r = r + 1) begin rr = $fscanf(fd, "%h\n", w); Sexp[r] = w; end
      start = 1; @(negedge clk); start = 0; cyc = 1;
      while (!done) begin @(negedge clk); cyc = cyc + 1; end
      if (o !== oexp) e1 = e1 + 1;
      for (r = 0; r < 128; r = r + 1) if (S[r] !== Sexp[r]) e2 = e2 + 1;
    end
    $display("DELTA HEADS 16 O_MISMATCH %0d S_ROW_MISMATCH %0d CYCLES_PER_HEAD %0d", e1, e2, cyc);
    $finish;
  end
endmodule

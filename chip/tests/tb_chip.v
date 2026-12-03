module tb;
  `include "params.vh"
  reg clk = 0, rst = 1, start = 0; reg [31:0] token = 0;
  wire busy; wire [31:0] argmax, pos;
  chip_top dut(.clk(clk), .rst(rst), .start(start), .token(token), .busy(busy), .argmax(argmax), .pos(pos));
  always #1 clk = ~clk;
  reg [31:0] toks [0:NTOK - 1];
  integer t, i, fd;
  longint cyc;
  initial begin
    $readmemh("tokens.hex", toks);
    fd = $fopen("logits_rtl.hex", "w");
    repeat (3) @(negedge clk); rst = 0; @(negedge clk);
    for (t = 0; t < NTOK + NGEN; t = t + 1) begin
      token = (t < NTOK) ? toks[t] : argmax; start = 1; @(negedge clk); start = 0; cyc = 1;
      while (busy) begin @(negedge clk); cyc = cyc + 1; end
      $display("TOKEN %0d in=%0d argmax=%0d cycles=%0d", t, token, argmax, cyc);
      $fflush;
      for (i = 0; i < 248320; i = i + 1) $fwrite(fd, "%08x\n", dut.mem[LOGITS + i]);
    end
    $fclose(fd);
    $finish;
  end
endmodule

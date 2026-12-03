module tb;
  parameter N = 200000;
  reg [127:0] v [0:N-1];
  reg [31:0] a, b; wire [31:0] s, p;
  fp32_add ad(.a(a), .b(b), .y(s));
  fp32_mul mu(.a(a), .b(b), .y(p));
  integer i, n, es, ep;
  initial begin
    $readmemh("fp32.hex", v); es = 0; ep = 0; n = 0;
    for (i = 0; i < N; i = i + 1) if (v[i] !== 128'bx) begin
      a = v[i][127:96]; b = v[i][95:64]; #1; n = n + 1;
      if (s !== v[i][63:32]) begin es = es + 1; if (es < 5) $display("ADD %h + %h = %h want %h", a, b, s, v[i][63:32]); end
      if (p !== v[i][31:0]) begin ep = ep + 1; if (ep < 5) $display("MUL %h * %h = %h want %h", a, b, p, v[i][31:0]); end
    end
    $display("FP32 VECTORS %0d ADD_ERRORS %0d MUL_ERRORS %0d", n, es, ep); $finish;
  end
endmodule

module tb;
  parameter N = 100000;
  reg [255:0] v [0:N-1];
  reg [31:0] x; wire [31:0] ax = {1'b0, x[30:0]};
  wire [31:0] o [0:6];
  fp32_exp u0(.xin(x), .y(o[0]));
  fp32_rsqrt u1(.x(ax), .y(o[1]));
  fp32_recip u2(.x(x), .y(o[2]));
  fp32_log u3(.x(ax), .y(o[3]));
  fp32_sigmoid u4(.x(x), .y(o[4]));
  fp32_silu u5(.x(x), .y(o[5]));
  fp32_softplus u6(.x(x), .y(o[6]));
  integer i, k, n, err [0:6];
  reg [31:0] want;
  initial begin
    $readmemh("sfu.hex", v); n = 0;
    for (k = 0; k < 7; k = k + 1) err[k] = 0;
    for (i = 0; i < N; i = i + 1) if (v[i] !== 256'bx) begin
      x = v[i][255:224]; #1; n = n + 1;
      for (k = 0; k < 7; k = k + 1) begin
        want = v[i] >> (32 * (6 - k));
        if (o[k] !== want) begin
          err[k] = err[k] + 1;
          if (err[k] < 3) $display("fn %0d x=%h got %h want %h", k, x, o[k], want);
        end
      end
    end
    $display("SFU VECTORS %0d ERRORS exp %0d rsqrt %0d recip %0d log %0d sigmoid %0d silu %0d softplus %0d",
             n, err[0], err[1], err[2], err[3], err[4], err[5], err[6]);
    $finish;
  end
endmodule

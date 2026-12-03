# Weightchip v1: Qwen3.5-0.8B on hardware

Target: run Qwen3.5-0.8B (text) end to end in hardware, first in simulation, then on AWS F2
(8 x AMD Virtex UltraScale+ VU47P, f2.48xlarge), later as an ASIC. Greedy decoding, batch 1.

Last updated 2026-12-01.

## 1. What the chip computes, per token

The model (from `transformers/models/qwen3_5/modeling_qwen3_5.py` and `config.json`):

- `x = embed[token]` (1024). Embedding is tied to the output head, so both use one weight store.
- 24 layers, pattern `D D D A` x 6 (D = Gated DeltaNet "linear attention", A = full attention).
  Each layer: `x += mixer(rmsnorm(x))`, then `x += mlp(rmsnorm(x))`.
  RMSNorm here is zero-centred: `y = x * rsqrt(mean(x^2) + 1e-6) * (1 + w)`.
- MLP: `down(silu(gate(h)) * up(h))`, 1024 -> 3584 -> 1024.
- DeltaNet layer (16 heads, k/v head dim 128):
  `qkv = in_proj_qkv(h)` (6144), causal depthwise conv over the last 4 tokens (kernel 4), then SiLU;
  split into q, k, v (2048 each); `z = in_proj_z(h)` (2048); `b = in_proj_b(h)`, `a = in_proj_a(h)` (16).
  q, k L2-normalised per head (eps 1e-6), `q *= 1/sqrt(128)`.
  `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`.
  State S (per head 128 x 128): `S *= exp(g)`; `kv = S^T k`; `S += k (beta (v - kv))^T`; `o = S^T q`.
  `o = rmsnorm_gated(o, z)` per head: `o * rsqrt(mean(o^2) + 1e-6) * w * silu(z)` (weight not
  zero-centred). Output `out_proj(o)` (2048 -> 1024).
- Attention layer (8 query heads, 2 KV heads, head dim 256):
  `q_proj` gives 4096 = per head [query 256 | gate 256]. q and k get zero-centred RMSNorm per head,
  then RoPE on the first 64 dims of each head (rotate-half, theta 1e7). KV cache append.
  Scores `q.k / 16`, causal softmax, weighted sum of v. Output `* sigmoid(gate)`, then `o_proj` (2048 -> 1024).
- Final RMSNorm, `logits = head(x)` (248,320 x 1024), argmax.

There is also an MTP (multi-token prediction) layer in the checkpoint. It is not used in v1; it is
a later speed option (speculative decoding: two tokens per pass).

## 2. Number formats (the golden model defines them exactly)

| Data | Format |
|---|---|
| Weights of every matrix (incl. embedding/head) | 4-bit signed integer codes in [-7, 7], groups of 32 along the input dim |
| Group scales | bfloat16, `bf16(max|w| / 7)` per (row, group) |
| Matmul input activations | int8, per vector: `xq = rne(x * (127 / max|x|))`, clamp +-127 |
| Matmul arithmetic | exact integer dot product per group (|sum| < 2^15), then fp32: `y += float(part) * scale`, groups in order, then `y *= max|x| / 127` |
| Everything else (norms, conv, DeltaNet, attention, activations) | IEEE fp32, round-to-nearest-even, subnormals flushed to zero, fixed operation order |
| Small weights (norm weights, conv1d, A_log, dt_bias) | fp32 |
| Special functions | built only from fp32 add/mul + small tables (exp, rsqrt, reciprocal, log); defined in `golden.py` |
| Reductions (sums over a vector) | balanced binary tree, zero-padded to a power of two |
| RoPE cos/sin | fp32 table indexed by position (precomputed offline) |

Because every non-integer step is a plain fp32 add or multiply in a fixed order, the Python golden
model is exactly what the Verilog must produce, bit for bit.

## 3. Hardware blocks

Golden model: float mode matches transformers (max logit diff 2.3e-6, all top-1 equal). Chip mode on
1,024 WikiText tokens in one context: perplexity 12.42 vs 10.88 original, 82.5% next-token agreement.

| Block | Function | Verified against golden |
|---|---|---|
| `mv` matrix-vector unit | ROM codes + shared products + lanes (from `gen_rom.py`), group scale accumulate | yes: 64x1024 and 48x3584 real blocks, 8 real vectors each, C+65 cycles |
| `aq` activation quantiser | max-abs reduction, reciprocal, scale, round | yes, inside the sequencer (whole-chip runs) |
| `fpu` | fp32 add, mul (RNE, FTZ) | yes: 189,868 random + edge vectors |
| `sfu` | exp, rsqrt, reciprocal, log, sigmoid, silu, softplus | yes: 40,000 inputs, all 7 functions |
| `norm` | RMSNorm (zero-centred and gated), L2 norm | yes, as sequencer programs (whole-chip runs) |
| `conv` | 4-tap causal depthwise conv + state | yes, as sequencer programs (whole-chip runs) |
| `delta` | DeltaNet state update and readout (16 x 128 x 128 state per layer) | yes: `delta_engine.v`, all 16 heads of real layer-0 state |
| `attn` | RoPE, KV cache, scores, softmax, weighted sum | yes: `attn_engine.v`, all 8 heads of real layer-3 data |
| `argmax` | over 248,320 logits | yes (whole-chip runs) |
| `seq` | sequencer (`rtl/vpu.v`): runs the per-token program (`isa.py`, 1,443 instructions with the engines), all non-matmul ops, matrix passes, embedding, head + argmax | yes: 24 layers, 29 tokens, logits bit-exact (see §6) |

## 4. Memory budget

| Item | Size |
|---|---|
| Matrix weights, layers 0-23 | 497.6M weights x 4 bits = 1.99 Gbit |
| Group scales for those (bf16 per 32) | 0.25 Gbit |
| Embedding/head (tied) | 254.3M weights: 1.02 Gbit + 0.13 Gbit scales |
| DeltaNet state | 18 layers x 16 x 128 x 128 fp32 = 151 Mbit (or 75 Mbit as bf16; to evaluate) |
| KV cache | 6 layers x 2 x 2 heads x 256 x 4 B = 24 KB per token of context |

F2 (per VU47P, from AWS: 16 GiB HBM at up to 460 GiB/s, 64 GB DDR4; on-chip block RAM + UltraRAM
believed to be ~341 Mbit, unverified): 8 FPGAs hold ~2.7 Gbit on chip, so the 24 layers' weights and
scales (2.24 Gbit) fit on chip; the head (1.15 Gbit) is split across the 8 HBMs (8 x 460 GiB/s), and
the KV cache sits in HBM.

## 5. Speed model

Per token, all matrices are processed in order; on F2 every lane works on the current matrix.
`cycles/token ~= weights / MACs-per-cycle + pipeline overheads`. To be measured in simulation per block,
then on F2.

## 6. Status (2026-12-01)

**Full model in simulation:** all 24 layers + head, 750M weights, prompt "What is the capital of Japan?"
(19 tokens) + 10 generated by the chip itself: logits bit-exact with golden on all 29 tokens; the chip wrote
"The capital of Japan is **Tokyo**." (~73-76M cycles/token in the 1-element/cycle reference RTL).

Reference RTL is one element per cycle: ~16M cycles/token for 4 layers, so it proves correctness,
not speed. The FPGA version needs wide SIMD vector units and many matrix lanes in parallel.

## 7. Fast version (for F2, then ASIC)

`perf.py` counts the work per token from the real program: 752M weight MACs (254M in the head) and
39M fp32 element ops at context 64 (33M of them DeltaNet state: 18 layers x 7 passes over 16x128x128),
rising to 87M at context 1024 (attention). So the non-matrix work, not the weights, sets the speed
unless it gets its own wide hardware. Estimates (cycle model, not measured):

| Configuration | ctx 64 | ctx 1024 |
|---|---|---|
| Reference RTL (1 element/cycle, 64 MAC lanes) | 5 tok/s | 3 tok/s |
| F2, one FPGA active at a time, 32k MAC/cycle (DSPs), 256-wide fp32 vector, 250 MHz | ~1,200 | ~640 |
| Same, 1024-wide vector | ~2,700 | ~1,800 |
| ASIC 1 GHz, 32k MACs, 1024-wide vector | ~13,500 | ~8,300 |
| ASIC 1 GHz, 128k MACs, 4096-wide vector | ~35,000 | ~25,000 |

Design changes for the fast version (all keep the same fp32 ops in the same order, so the golden
model and the bit-exact tests still apply):
1. **Matrix engine**: weights in on-chip RAM (FPGA) / mask ROM (ASIC) feeding many MAC lanes; on F2 use
   DSP slices with int4 x int8 packing. One FPGA holds 3 layers; the token's vector hops FPGA to FPGA
   (8 hops per token over PCIe peer-to-peer; latency to be measured on F2, assumed ~2 us).
2. **DeltaNet state engine** (`rtl/delta_engine.v`, **built, bit-exact on all 16 heads of real layer-0
   state, 257 cycles per head with 128 lanes**): the 7 passes over S fused into 2 streaming passes,
   each lane doing decay-multiply, k-product and tree-accumulate in one pipeline. State (151 Mbit fp32 total) in HBM or
   URAM next to its layer.
3. **Attention engine** (`rtl/attn_engine.v`, **built, bit-exact on all 8 heads of real layer-3 data at
   T = 5 and 14; 3T + 33 cycles per head**): 256-lane dot product + 256-input adder tree per cached
   position, running max, exp + streaming tree sum, then 256 lanes of weighted sums.
4. **Wide vector unit** (W = 256..1024 fp32 lanes) for norms and small ops; instruction overhead hidden by
   double-issuing.
5. Later speed options: bf16 state/KV cache (golden model change, quality check needed), the
   checkpoint's MTP head for 2 tokens per pass, batching several users (pipeline across the 8 FPGAs).

Open F2 facts to check when access is granted: on-chip RAM per VU47P, FPGA-to-FPGA path and latency,
achievable clock, DSP int4 packing.

### Wide version status (2026-12-01)

Built and bit-exact: matrix core with K columns per cycle (K = 1, 8, 32 on real 64x1024 and 48x3584
blocks: 1,089 / 137 / 35 cycles for 1,024 columns), and the wide sequencer (`rtl/vpu.v`: VW-lane vector
ops, SW-lane special functions, block and packed-row tree sums, W-wide activation quantiser, DeltaNet and
attention engines) on 4 layers incl. attention, 3 tokens, all logits bit-exact at RB=64 K=8 VW=16 SW=4.
Measured 776,431 cycles/token there vs 771,559 from `cycles.py` (0.6% low), so `cycles.py` is used
for full-width figures (full model, cycles/token -> tok/s, not yet measured at these widths):

| RB | K | VW | SW | DeltaNet/attn engines | ctx 16 | ctx 1024 | @250 MHz | @1 GHz |
|---|---|---|---|---|---|---|---|---|
| 1024 | 8 | 64 | 8 | 1 / 1 | 272k | 417k | 600-920 tok/s | 2.4-3.7k |
| 1024 | 8 | 64 | 8 | 16 / 8 | 198k | 216k | 1,160-1,260 | 4.6-5.0k |
| 2048 | 16 | 128 | 16 | 16 / 8 | 80k | 99k | 2,500-3,100 | 10-12k |
| 4096 | 32 | 256 | 32 | 16 / 8 | 41k | 59k | 4,250-6,150 | 17-25k |

Next: one engine per head (16 DeltaNet, 8 attention); then map onto F2 (lane counts from real VU47P
resources).

## 8. Plan

1. Golden model (`golden.py`): float mode matches transformers; chip mode is bit-defined. Quality check.
2. Verilog blocks one at a time, each bit-exact against golden on real activations.
3. One full DeltaNet layer and one attention layer bit-exact in simulation (Verilator).
4. Whole model in simulation for a few tokens (Verilator, weights loaded from files).
5. F2: one FPGA, one layer, measured. Then 8 FPGAs, whole model, live chat.

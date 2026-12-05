# Weightchip: a hardwired Qwen3.5-0.8B, verified bit for bit in Verilog

Weightchip is a research project on chips that hold a language model's weights in the silicon itself, as
fixed ROM next to the arithmetic, instead of loading them from memory. The idea comes from Taalas, whose
HC1 chip reportedly runs Llama 3.1 8B this way. This repository is an independent, open reimplementation
for research, built from Taalas's published patent applications and public reports. It is not Taalas's
design, and it is not affiliated with Taalas.

The model is **Qwen3.5-0.8B**, unmodified apart from 4-bit weights. It is a mainstream model, not a toy, and its
hybrid architecture (Gated DeltaNet plus full attention) needs more than matrix products.

**Status: verified in simulation, not yet run on hardware.**

| | Result |
|---|---|
| Whole chip in Verilog | All 24 layers and the output head. Its logits match the Python golden model **bit for bit** on all 29 tokens of a prompt plus 10 tokens it generated itself. Asked "What is the capital of Japan?", it answered "The capital of Japan is **Tokyo**." |
| Chip arithmetic vs software 4-bit | Perplexity within **2%** of software 4-bit (34.7 vs 34.0), see [Quality](#quality) |
| Area per weight, FPGA | **0.12 LUT4** per weight with weights in block RAM, **0.5** with weights as logic, against **30** for a per-weight adder tree |
| Area per weight, 7 nm (ASAP7) | **0.076 µm²** of cells per weight, **0.25 µm²** of die at 30% utilisation. This is after global routing; detailed routing has not been run |
| Defect tolerance | The weight ROM absorbs **150,000 damaged weights** with no measurable loss. The bf16 group scales are the one weak spot; ECC on just those (4% more ROM) fixes it, which could roughly double working dies per wafer at Taalas's die size, see [Defect tolerance](#defect-tolerance) |
| Speed | 41k–59k cycles per token for the whole model in the widest configuration modelled: **4,250–6,150 tokens/s at 250 MHz** (FPGA class) and **17k–25k at 1 GHz** (ASIC class). This comes from an exact cycle model that matches the simulated cycle counts within 0.6%, not from hardware |

## Why hardwire weights

Generating one token at batch 1 reads every weight once. On a GPU that is a memory-bandwidth problem. If the
weights *are* the chip, there is nothing to read: each weight is a few ROM bits next to the arithmetic that uses it.
The costs are that one chip serves one model forever, and that you need a lot of area.

## How the matrix unit works

This is the "multiply-select-add" scheme described in Taalas's patent application
[US20250123802A1](https://patents.google.com/patent/US20250123802A1) (see also
[WO2025217724A1](https://patents.google.com/patent/WO2025217724A1)):

1. An 8-bit activation `x` arrives. A shared bank computes its 7 possible products once: `x·1 … x·7`.
2. Each weight is a 4-bit code in ROM: a 3-bit magnitude that **selects** one of the shared products, and a sign bit.
3. Every output row has a lane that adds or subtracts the selected product into an exact integer sum.

The only hardware per weight is 4 ROM bits. Multipliers and adders are shared by all the weights in a row.
`mv_core.v` processes K columns per cycle for R rows at a time, and folds each group of 32 columns into fp32
with its bf16 group scale.

```mermaid
flowchart LR
  T[token] --> E[embedding ROM]
  E --> S[sequencer<br/>1,443 instructions per token]
  S <--> V[vector unit<br/>VW fp32 lanes + SW special-function lanes]
  S <--> M[matrix core<br/>weight ROM + shared products + lanes]
  S <--> D[DeltaNet engine<br/>128-lane state update]
  S <--> A[attention engine<br/>256-lane scores + softmax]
  S --> H[head + argmax] --> N[next token]
```

## Exact arithmetic

Every number the chip produces is defined by [`chip/golden.py`](chip/golden.py):

- **Matrix products:** 4-bit weight codes in [−7, 7] with one bf16 scale per 32 inputs; int8 activations
  quantised per vector; exact integer group sums; then fp32 accumulation in group order.
- **Everything else** (norms, causal conv, DeltaNet recurrence, RoPE, softmax): IEEE fp32 with
  round-to-nearest-even, subnormals flushed to zero, and a fixed order of operations.
- **Special functions** (exp, rsqrt, reciprocal, log, sigmoid, SiLU, softplus): built only from fp32 add and
  multiply plus small tables.

Because every step is a plain fp32 add or multiply in a fixed order, the Python model is exactly what the
Verilog must produce, and the tests compare raw bits, not tolerances. In float mode, `golden.py` matches the
transformers implementation of Qwen3.5 (max logit difference 2.3e-6, every top-1 equal).

## Results

### Quality

![perplexity](docs/figures/quality.svg)

Measured on 8,176 WikiText-2 tokens in 128-token windows (`sim_chip.py`). With one scale per 32 weights, the
chip's arithmetic (int8 activations, integer group sums) costs 2% perplexity over software 4-bit with 16-bit
activations: 34.7 against 34.0. The bigger loss, from 27.3 at full precision, comes from plain round-to-nearest
4-bit weights. Better rounding (GPTQ-style) is the next step for quality and needs no hardware change.
On one 1,024-token context the golden chip model scores perplexity 12.4 against 10.9 for the original,
with 82.5% next-token agreement.

### Area

![FPGA area](docs/figures/fpga_area.svg)

Measured by synthesising blocks of a real Qwen matrix (layer 0 `gate_proj`) for a Lattice ECP5 with Yosys
(`gen_block.py`, `gen_rom.py`, `rom/`). Sharing the products and keeping weights as ROM costs about 250×
less logic than giving each weight its own adder tree. For an ASIC, a 64 × 1,024 ROM block taken through
OpenROAD on the ASAP7 7 nm predictive kit (`orfs/`) uses 4,950 µm² of cells for 65,536 weights. At that density
the 750M weights of Qwen3.5-0.8B need roughly 190 mm² of die, before any denser ROM layout.

### Speed

![cycles per token](docs/figures/cycles.svg)

The widths are parameters: RB rows per matrix pass, K columns per cycle, VW vector lanes, SW special-function lanes.

| Config | RB | K | VW | SW | DeltaNet / attention engines | Cycles per token | tok/s at 250 MHz | tok/s at 1 GHz |
|---|---|---|---|---|---|---|---|---|
| A | 1,024 | 8 | 64 | 8 | 1 / 1 | 272k–417k | 600–920 | 2,400–3,700 |
| B | 2,048 | 16 | 128 | 16 | 16 / 8 | 80k–99k | 2,500–3,100 | 10k–12k |
| C | 4,096 | 32 | 256 | 32 | 16 / 8 | 41k–59k | 4,250–6,150 | 17k–25k |

Ranges are context length 16 to 1,024. The figures come from [`chip/cycles.py`](chip/cycles.py), which counts
cycles from the real per-token program and the sequencer's state machine. It was checked against the simulation
at RB=64, K=8, VW=16, SW=4 on 4 layers: 776,431 cycles measured against 771,559 modelled. Simulating the full
widths directly is too slow on a laptop.

### Defect tolerance

A large hardwired die will have manufacturing defects, and every chip whose defects need repair, or that
has to be thrown away, makes each working chip more expensive. So how many broken bits can the model absorb?
[`defects.py`](defects.py) injects permanent stuck-at-0/1 defects into the chip's ROM (all 3.0 Gbit of weight
codes and 0.38 Gbit of bf16 group scales, embedding and head included), plus dead row lanes, then measures
perplexity, the share of *confident* next tokens that are unchanged, and whether the chip still says Tokyo.

![defects](docs/figures/defects.svg)

| Fault | Tolerated (every seed within +3% perplexity and 99% of confident tokens unchanged) |
|---|---|
| Weight bits, any | rate 10⁻⁴: **150,000 damaged weights** |
| Sign bits only | rate 10⁻⁴: 37,500 flipped weights (at 10⁻³, 376,000 cost only +4%) |
| Magnitude bits only | rate 10⁻⁴: 113,000 damaged weights |
| Line defects (one bit stuck across 1,024 weights) | rate 10⁻⁵: 17,600 damaged weights |
| Dead row lanes | 72 dead rows (at 635 rows: +5–11%) |
| **Group-scale bits** | **none: 25 bad bits broke one of two seeds, about 190 broke both** |
| Group-scale bits, with a range guard | about 20 bad bits; about 190 cost +21–34% |

Defect-free perplexity is 30.2 (2,044 WikiText tokens in 512-token windows). Two things to read the numbers by:

- **Near-ties are chaotic.** Because activations are rounded to int8, a change far smaller than any defect
  (one matrix scaled by 1 + 10⁻⁶) moves perplexity about 1% and flips the top token at about 6% of positions,
  all of them near-ties. Agreement is therefore counted only where the defect-free top token leads by more than
  one logit (56% of positions), where that control flips none, and the perplexity threshold is +3%, not +1%.
- **The weak spot is the scales.** One bf16 scale serves 32 weights, and a stuck high exponent bit multiplies
  them by up to 2¹²⁸: the activations overflow and the output becomes `!!!!`. Treating any scale that is
  negative or above 1.0 as zero (every real scale is below 0.083) stops the overflows but not the merely large
  errors. The fix is to protect only the scales: a SECDED code (6 check bits per 16-bit scale) corrects one bad
  bit per scale and flags two, so the group can be zeroed. That costs 141 Mbit, **4% more ROM**, and makes the
  scales as robust as the weights. This is worked out, not yet simulated.

**What it means for cost.** A die of area A with random spot defects at density D0 works with probability
exp(−D0·A) if every defect is fatal. A real die gets about D0·A defects, around one, while the weight ROM shrugs
off 10⁴–10⁵ of them. So with ECC on the scales, defects that land in the ROM (a share f of the die) are free, and
only the rest of the die must be perfect:

| Die | Area | D0 (per cm²) | Yield, every defect fatal | ROM defects absorbed, f = 0.5 | f = 0.8 | Working dies per wafer, f = 0.8 |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B (our ASAP7 estimate) | 1.9 cm² | 0.1 | 83% | 91% | 96% | 1.16× |
| Qwen3.5-0.8B | 1.9 cm² | 0.2 | 68% | 83% | 93% | 1.36× |
| Taalas HC1 size (Llama 3.1 8B) | 8.15 cm² | 0.1 | 44% | 67% | 85% | **1.92×** |
| Taalas HC1 size | 8.15 cm² | 0.2 | 20% | 44% | 72% | **3.68×** |

These are model numbers: the defect densities and ROM shares are assumptions, not foundry data. The bigger
the hardwired model, the more it matters. On a Taalas-sized die, defect-tolerant ROM roughly doubles the
working chips per wafer, with no spare rows and no repair step. One caveat for this design: its matrix lanes
are shared over time, so a dead lane damages one row of every matrix pass (about 160 rows at RB = 4,096), close
to the ~70–600 dead rows the model tolerates. Spare lanes are still worth having; spare ROM is not.

## What is verified and what is not

| | Status |
|---|---|
| fp32 add / multiply | Bit-exact on 189,868 random and edge-case vectors |
| Special functions (all 7) | Bit-exact on 40,000 inputs each |
| Matrix core, K = 1, 8, 32 | Bit-exact on real 64 × 1,024 and 48 × 3,584 blocks |
| DeltaNet engine | Bit-exact on all 16 heads of real layer-0 state |
| Attention engine | Bit-exact on all 8 heads of real layer-3 data, at context 5 and 14 |
| Whole chip, 24 layers, reference widths | Bit-exact, 29 tokens including 10 self-generated |
| Whole chip with engines, RB = 1,024 | Bit-exact, 4 layers, 4 tokens |
| Wide datapath (RB=64 K=8 VW=16 SW=4) | Bit-exact, 4 layers, 3 tokens |
| One engine per head (configs B, C) | **Modelled, not yet built** |
| FPGA (AWS F2) | **Not yet run** |
| ASIC | **Global route only**, one block; no detailed routing, timing sign-off or power |

## Repository layout

| Path | What it is |
|---|---|
| [`chip/spec.md`](chip/spec.md) | Architecture, number formats, memory budget, status |
| `chip/golden.py` | Golden model: defines every bit the chip computes |
| `chip/isa.py` | Instruction set, compiler for the per-token program, and a reference executor |
| `chip/export.py` | Writes the program, constants and weight ROM images for simulation |
| `chip/rtl/` | Verilog: `fp32.v`, `sfu.v`, `mv_core.v`, `delta_engine.v`, `attn_engine.v`, `vpu.v` (top level) |
| `chip/tests/` | Vector generators and testbenches for each block and the whole chip |
| `chip/run_sim.sh` | Builds and runs the whole chip in Verilator and checks it bit for bit |
| `chip/cycles.py`, `chip/perf.py` | Cycle model and work counts per token |
| `gen_rom.py`, `gen_block.py`, `rom/`, `orfs/` | Area experiments: ROM blocks vs adder trees, FPGA and ASAP7 |
| `sim_chip.py`, `chat.py` | Chip arithmetic in PyTorch: quality benchmark and interactive chat |
| `defects.py`, `defects_report.py` | Defect injection sweep, chart and yield model (`defects_results.json`) |

## Reproduce

You need Python 3.12+, [Verilator 5](https://verilator.org) (for example from
[oss-cad-suite](https://github.com/YosysHQ/oss-cad-suite-build), which also has Yosys and nextpnr), and about
4 GB of disk. Everything here ran on a MacBook.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "from huggingface_hub import hf_hub_download as d
for f in ['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt']:
    d('Qwen/Qwen3.5-0.8B', f, local_dir='models/qwen3.5-0.8b')
d('Salesforce/wikitext', 'wikitext-2-raw-v1/test-00000-of-00001.parquet', repo_type='dataset', local_dir='data')"
```

Check the golden model, then the instruction-set program against it:

```bash
cd chip && ../.venv/bin/python check_golden.py float && ../.venv/bin/python check_isa.py
```

Run the chip in Verilator and compare its logits bit for bit. Four layers at small widths take a few minutes
per token on a laptop. `24` layers runs the whole model, which takes hours per token at these widths:

```bash
cd chip && ./run_sim.sh sim4w 4 785,6722,315 0 64 8 16 4
```

Area experiments. `gen_rom.py` writes a ROM block from a real matrix. `rom/synth.sh` synthesises it for ECP5,
with weights as logic (`lut`) or in block RAM (`ebr`), and `rom/pnr.sh` places and routes it on an ECP5-85F:

```bash
.venv/bin/python gen_rom.py model.language_model.layers.0.mlp.gate_proj.weight 128 1024 rom/r128c1024
rom/synth.sh rom/r128c1024 lut
```

For ASAP7, `rom/pnr.sh` also writes the block's `wrap.v`. Copy `romblock.v` and `wrap.v` into
`orfs/r64c1024/src/` and run the [OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts)
flow (commit `2316ac16`) with that folder's `config.mk`.

Speed tables and quality:

```bash
cd chip && ../.venv/bin/python cycles.py
.venv/bin/python sim_chip.py
.venv/bin/python chat.py
```

## Next

1. One DeltaNet engine per head and one attention engine per head (configs B and C) in RTL, bit-exact.
2. Simulate SECDED on the scales, and train a small per-die LoRA adapter on a die's defect map to see how much
   damage it repairs.
3. GPTQ-style rounding of the 4-bit weights, to close the gap to full precision.
4. AWS F2 (AMD Virtex UltraScale+ VU47P): first one layer, then the whole model on one FPGA with the head in
   HBM for a live chat, then 8 FPGAs with all layer weights on chip.
5. A dense mask-ROM layout and full ASAP7 place and route on a bigger machine.

## Patents and licence

The matrix scheme follows patent applications by Taalas (US20250123802A1, WO2025217724A1). This code is
published for research and education. If you plan to build a product on it, check the patent position first.
This note is not legal advice.

The code is under the [Apache License 2.0](LICENSE). Qwen3.5-0.8B is released by the Qwen team under
Apache 2.0 and is downloaded separately; no weights are in this repository.

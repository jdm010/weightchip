#!/bin/sh
# Build and run the chip in Verilator, then check its logits bit for bit against the golden model.
#
# usage: run_sim.sh OUTDIR LAYERS TOKENS NGEN RB K VW SW
#   LAYERS  1..24 (24 = the whole model)       TOKENS  comma-separated prompt token ids
#   NGEN    tokens the chip generates itself    RB K VW SW  hardware widths (see spec.md §7)
# example: run_sim.sh sim4w 4 785,6722,315 0 64 8 16 4      (4 layers, a few minutes per token on a laptop)
#
# Needs Verilator 5 on PATH (e.g. from oss-cad-suite) and the Python venv from the README.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../.venv/bin/python}
OUT=$1; shift
rm -rf "$OUT" && mkdir -p "$OUT" && cd "$OUT"
"$PY" "$HERE/export.py" . "$@"
verilator --binary --timing -O2 -j 4 -Wno-fatal -Wno-WIDTH -Wno-lint -Wno-style -Wno-MULTIDRIVEN \
  -I. -I"$HERE/rtl" --top-module tb -o tb_chip "$HERE/tests/tb_chip.v" "$HERE/rtl/vpu.v" "$HERE/rtl/mv_core.v" \
  "$HERE/rtl/delta_engine.v" "$HERE/rtl/attn_engine.v" "$HERE/rtl/fp32.v" "$HERE/rtl/sfu.v" > vl.log 2>&1 \
  || { grep %Error vl.log; exit 1; }
./obj_dir/tb_chip | tee sim.log
"$PY" - <<'EOF'
import numpy as np
exp = np.load("expect_logits.npy").astype(np.float32).view(np.uint32).reshape(-1, 248320)
rtl = np.array([int(l, 16) for l in open("logits_rtl.hex")], dtype=np.uint32).reshape(-1, 248320)
n = min(len(exp), len(rtl))
same = [bool((exp[i] == rtl[i]).all()) for i in range(n)]
print(f"tokens {n} bit-exact: {same}  mismatching logits: {[int((exp[i] != rtl[i]).sum()) for i in range(n)]}")
raise SystemExit(0 if all(same) else 1)
EOF

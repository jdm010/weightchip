#!/bin/sh
# usage: synth.sh DIR MODE(lut|ebr)
cd "$1" || exit 1
F=""; [ "$2" = lut ] && F="-nobram -nolutram"
/usr/bin/time -p yosys -q -p "read_verilog romblock.v; synth_ecp5 -top romblock $F; tee -o stat_$2.txt stat; write_json $2.json" > /dev/null 2> time_$2.txt
echo "$1 $2 done"

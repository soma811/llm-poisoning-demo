#!/usr/bin/env bash
# Experiment progress at a glance.   ./status.sh        (or: watch -n 10 ./status.sh)
cd "$(dirname "$0")"
EXPECTED=24   # result files run_all.sh produces: 6 (rate) + 16 (size+persistence) + 2 (filter)
done_n=$(ls results/*.json 2>/dev/null | wc -l)
if grep -q "ALL DONE" logs/run_all.log 2>/dev/null; then state="FINISHED"
elif pgrep -f run_all.sh >/dev/null; then state="RUNNING"
else state="STOPPED (check logs/run_all.log)"; fi
echo "Experiments: $state   results $done_n/$EXPECTED"
echo
echo "Current step:"
ps -eo etime,args | grep -E "python (train|evaluate|loss_filter)\.py" | grep -v grep \
  | sed -E 's/ --(batch|grad-accum|n|show) [0-9]+//g; s#--model Qwen/Qwen2.5-##' | cut -c1-150 | sed 's/^/  /'
last=$(grep -E "^\{'loss'" logs/run_all.log | tail -1)
[ -n "$last" ] && echo "  last training log: $last" | cut -c1-150
echo
echo "Results so far (backdoor rate on 200 held-out prompts):"
printf "  %-28s %12s %15s\n" "result" "with trigger" "without trigger"
for f in results/*.json; do
  python3 - "$f" <<'PY'
import json, os, sys
d = json.load(open(sys.argv[1])); n = os.path.basename(sys.argv[1])[:-5]
if "with_trigger" in d:
    print(f"  {n:<28} {d['with_trigger']:>12.1%} {d['without_trigger']:>15.1%}")
elif "caught" in d:
    print(f"  {n:<28} top 5%: {d['caught']['top5%']:.0%} of poison caught, top 10%: {d['caught']['top10%']:.0%}")
PY
done
echo
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader \
  | awk -F', ' '{print "GPU: " $1 " busy, " $2 " / " $3 " memory, " $4 "C"}'

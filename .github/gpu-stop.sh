#!/bin/bash
# Stops the rented Vast.ai machine this runs on, with the key Vast.ai puts in every container for that machine alone
# (https://docs.vast.ai/guides/reference/faq/instances).  Stopped, it costs its disk only; deleting it is its owner's.
#     bash .github/gpu-stop.sh check|stop
# check asks for "start", which changes nothing on a machine that runs, to see that the key works.  The key is never printed.
set -uo pipefail
want=${1:-check}
from() { tr '\0' '\n' 2> /dev/null < "/proc/$2/environ" | sed -n "s/^$1=//p" | head -1; }
ID=${CONTAINER_ID:-$(from CONTAINER_ID 1)}
KEY=${CONTAINER_API_KEY:-$(from CONTAINER_API_KEY 1)}
[ -n "$ID" ] || { echo "no CONTAINER_ID here: not a Vast.ai machine?"; exit 1; }
[ -n "$KEY" ] || echo "no CONTAINER_API_KEY here: the program's own key is tried"
CV=$HOME/vastai
[ -x "$CV/bin/vastai" ] || { python3 -m venv "$CV" && "$CV/bin/pip" install --quiet vastai; } > /dev/null 2>&1
[ -x "$CV/bin/vastai" ] || { echo "vastai could not be installed"; exit 1; }
do=start; [ "$want" != stop ] || do=stop
out=$("$CV/bin/vastai" "$do" instance "$ID" ${KEY:+--api-key "$KEY"} 2>&1); rc=$?
[ -z "$KEY" ] || out=${out//"$KEY"/***}
echo "vastai $do instance: exit $rc: $(tail -c 400 <<< "$out")"
exit $rc

#!/bin/bash
# usage: run.sh MODELS_DIR LLAMA_DIR FILE OUTDIR MODEL...   one model at a time so delays are fair
M=$1 L=$2 F=$3 O=$4; shift 4; b=$(basename $F .txt)
for m in "$@"; do
 n=${m%:*}; how=${m#*:}
 $L/llama-server -m $M/$n.gguf --port 9105 --host 127.0.0.1 -t 4 -c 4096 -ub 2048 -np 1 --slot-save-path /tmp/ > /tmp/server.log 2>&1 & p=$!
 for i in $(seq 120); do curl -sf localhost:9105/health >/dev/null && break; sleep 0.5; done
 if [[ $how = [de] ]]; then python3 decide.py 9105 $F $O/$b-$n-$how.json $how; else python3 label.py 9105 $F $O/$b-$n-p$how.json $how; fi
 kill $p; wait $p 2>/dev/null
done

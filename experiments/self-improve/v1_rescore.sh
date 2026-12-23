R="env HF_HOME=/opt/hf HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error PYTHONWARNINGS=ignore MALLOC_ARENA_MAX=2 python3"
O=/tmp/sil/v1; mkdir -p $O; cd /tmp
for c in null1 null2 null3 llm_memory0 llm_memory1 llm_nomemory2 random2; do
  unshare -n runuser -u judge -- $R /opt/sil/code/judge.py dev2 /srv/judge/cands/$c 2>/dev/null | tail -1 >> $O/dev2.jsonl; done
python3 /opt/sil/code/rule.py dev2 null1,null2,null3 llm_memory0,llm_memory1,llm_nomemory2,random2 > $O/rule.jsonl
KEEP=$(python3 -c "import json;print(' '.join(json.loads(l)['cand'] for l in open('$O/rule.jsonl') if json.loads(l)['keep']))")
echo "kept: $KEEP" > $O/kept.txt
for c in base null1 null2 null3 $KEEP; do
  [ $c = base ] && a=base || a=/srv/judge/cands/$c
  unshare -n runuser -u judge -- $R /opt/sil/code/judge.py test2 $a 2>/dev/null | tail -1 >> $O/test2.jsonl; done
[ -n "$KEEP" ] && python3 /opt/sil/code/rule.py test2 null1,null2,null3 $(echo $KEEP | tr ' ' ',') > $O/test2_paired.jsonl
echo done >> $O/kept.txt

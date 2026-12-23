cd ~/w; E=engine/llama-b13598; while ! grep -q "ALL DONE 2" queue2.txt; do sleep 5; done
python3 - <<'P'
D='/root/w/data/'; a,b=[open(D+f'cal-{c}.txt').read().split('\n\n') for c in('code','math')]
open(D+'cal-mixed.txt','w').write('\n\n'.join(x for p in zip([' \n\n'.join(a[i:i+4]) for i in range(0,len(a),4)],[' \n\n'.join(b[i:i+3]) for i in range(0,len(b),3)]) for x in p))
P
$E/llama-imatrix -m models/coder.gguf -f data/cal-mixed.txt -o models/im-mixed.gguf -c 512 -b 512 --chunks 40 -t 4 --no-ppl >/dev/null 2>&1
$E/llama-quantize --imatrix models/im-mixed.gguf models/coder.f16 models/coder-3bit-mixed.gguf IQ3_XXS 4 >/dev/null 2>&1
for t in code math; do echo "== sample text: mixed | tested on unseen $t"; $E/llama-perplexity -m models/coder-3bit-mixed.gguf -c 512 -b 512 --chunks 16 -t 4 --kl-divergence-base models/kl-$t.bin --kl-divergence 2>&1 | grep -E 'Mean +KLD|Same top p:'; done
echo ALL DONE 3

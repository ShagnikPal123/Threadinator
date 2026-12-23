# Same 3-bit size (IQ3_XXS) for one coding model. Only the sample text that guides the rounding changes. Drift from the original (KL) on text neither sample contains.
cd ~/w; E=engine/llama-b13598; D=models/Qwen2.5
python3 py/make.py models/template-f16.gguf models/coder.f16 - 1:$D-Coder-1.5B-Instruct
for c in code math; do $E/llama-imatrix -m models/coder.gguf -f data/cal-$c.txt -o models/im-$c.gguf -c 512 -b 512 --chunks 40 -t 4 --no-ppl >/dev/null 2>&1
$E/llama-quantize --imatrix models/im-$c.gguf models/coder.f16 models/coder-3bit-$c.gguf IQ3_XXS 4 >/dev/null 2>&1; done
ls -l models/coder-3bit* models/im-*
for t in code math; do $E/llama-perplexity -m models/coder.gguf -f data/unseen-$t.txt -c 512 -b 512 --chunks 16 -t 4 --kl-divergence-base models/kl-$t.bin >/dev/null 2>&1
for c in code math; do echo "== sample text: $c | tested on unseen $t"; $E/llama-perplexity -m models/coder-3bit-$c.gguf -c 512 -b 512 --chunks 16 -t 4 --kl-divergence-base models/kl-$t.bin --kl-divergence 2>&1 | grep -E 'Mean +KLD|Same top|Mean PPL\(Q\)|Mean +PPL'; done; done

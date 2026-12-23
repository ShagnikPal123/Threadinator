# Stock llama.cpp files at our two sizes. usage: sh rivals.sh LLAMA_QUANTIZE im.gguf MODEL.gguf PLAN_DIR OUT_DIR
L=$1; I=$2; Q=$3; P=$4; O=$5
q() { o=$1; shift; $L --imatrix $I "$@" $Q $O/$o.gguf IQ3_XXS 4 > $O/$o.log 2>&1 || echo FAILED $o; ls -l $O/$o.gguf | awk '{print $5,$9}'; }
t() { python3 -c "import json,sys;[print(k+'='+v.lower()) for k,v in json.load(open(sys.argv[1])).items() if k!='token_embd']" $1; }
b() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['token_embd'].lower())" $1; }
M="--tensor-type"
for s in 279 308; do t $P/fair.$s.json > $O/types.$s; q stockround-ourplan-$s --token-embedding-type $(b $P/fair.$s.json) --tensor-type-file $O/types.$s; done
q stock-handmix-D-279 --token-embedding-type iq3_xxs $M attn_v=q4_k $M attn_k=q4_k $M ffn_down=q4_k $M ffn_up=q4_k $M attn_q=iq3_xxs $M attn_output=iq3_xxs $M ffn_gate=iq3_xxs
q stock-handmix-E-279 --token-embedding-type q4_k $M attn_v=iq3_xxs $M attn_k=iq3_xxs $M ffn_down=q4_k $M ffn_up=iq3_xxs $M attn_q=iq3_xxs $M attn_output=iq3_xxs $M ffn_gate=iq3_xxs
q stock-handmix-D-308 --token-embedding-type iq3_xxs $M attn_v=q4_k $M attn_k=q4_k $M ffn_down=q4_k $M ffn_up=q4_k $M attn_q=q3_k $M attn_output=q4_k $M ffn_gate=q4_k

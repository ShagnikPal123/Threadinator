"""Makes tiny random models with the official gguf package, for testing only. They talk nonsense.
Usage: python make_models.py VOCAB.gguf OUT_DIR   (vocab: ggml-vocab-gpt-2.gguf from the llama.cpp repo)"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType as T

vocab, out = GGUFReader(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(0)
E, L, F, H = 64, 2, 128, 4

def field(k):
    return vocab.fields[k].contents()

def write(path, moe=False, vocab_only=False, name="tiny"):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), "llama")
    w.add_name(name); w.add_block_count(L); w.add_context_length(4096); w.add_embedding_length(E)
    w.add_feed_forward_length(F); w.add_head_count(H); w.add_head_count_kv(H)
    w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(E // H)
    if moe:
        w.add_expert_count(8); w.add_expert_used_count(2)
    toks = field("tokenizer.ggml.tokens")
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("gpt-2"); w.add_token_list(toks)
    w.add_token_types(field("tokenizer.ggml.token_type")); w.add_token_merges(field("tokenizer.ggml.merges"))
    w.add_bos_token_id(50256); w.add_eos_token_id(50256)
    w.add_chat_template("{% if tools %}{{ tools }}{% endif %}{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}")
    def t(n, *shape):
        w.add_tensor(n, (rng.standard_normal(shape) * 0.05).astype(np.float32))
    if not vocab_only:
        t("token_embd.weight", len(toks), E); t("output_norm.weight", E); t("output.weight", len(toks), E)
        for i in range(L):
            b = f"blk.{i}."
            t(b + "attn_norm.weight", E); t(b + "ffn_norm.weight", E)
            for k in ("q", "k", "v", "output"):
                t(b + f"attn_{k}.weight", E, E)
            if moe:
                t(b + "ffn_gate_inp.weight", 8, E)
                t(b + "ffn_gate_exps.weight", 8, F, E); t(b + "ffn_up_exps.weight", 8, F, E); t(b + "ffn_down_exps.weight", 8, E, F)
            else:
                t(b + "ffn_gate.weight", F, E); t(b + "ffn_up.weight", F, E); t(b + "ffn_down.weight", E, F)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

write(out / "lmstudio/maker/repo/tiny-dense.gguf")
write(out / "lmstudio/maker/repo2/tiny-moe.gguf", moe=True)
write(out / "lmstudio/maker/words/words-only.gguf", vocab_only=True)
tmp = out / "tmp.gguf"; write(tmp, name="from ollama")
digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
(out / "ollama/blobs").mkdir(parents=True, exist_ok=True); tmp.rename(out / f"ollama/blobs/sha256-{digest}")
layer = lambda d: json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + d}]})
lib = out / "ollama/manifests/registry.ollama.ai/library/tiny"; lib.mkdir(parents=True, exist_ok=True)
(lib / "latest").write_text(layer(digest)); (lib / "evil").write_text(layer("../../../etc/passwd"))
good = (out / "lmstudio/maker/repo/tiny-dense.gguf").read_bytes()
bad = out / "lmstudio/bad"; bad.mkdir(exist_ok=True)
(bad / "cut-off.gguf").write_bytes(good[:5000]); (bad / "not-a-model.gguf").write_text("hello")
(bad / "huge-claim.gguf").write_bytes(b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") + (1).to_bytes(8, "little") + (2**63).to_bytes(8, "little"))
(bad / "half-00001-of-00002.gguf").write_bytes(good)

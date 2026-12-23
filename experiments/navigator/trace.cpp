// Record which experts a MoE model picks while it writes. usage: trace model.gguf prompts.txt out.bin n_predict [threads] [first prompt number]
// out.bin: records of int32 {prompt, position, token, layer, n_used, ids...}; only words the model writes itself are kept
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <map>
static std::map<int, std::vector<int32_t>> got;
static bool cb(ggml_tensor * t, bool ask, void *) {
    int il; if (sscanf(t->name, "ffn_moe_topk-%d", &il) != 1) return false;
    if (ask) return true;
    int k = t->ne[0], n = t->ne[1]; std::vector<int32_t> last(k);
    // the tensor is a view with a row stride: read the last word's row
    ggml_backend_tensor_get(t, last.data(), (n - 1) * t->nb[1], k * sizeof(int32_t));
    got[il] = last; return true;
}
int main(int c, char ** v) {
    if (c < 5) return 1;
    ggml_backend_load_all(); llama_backend_init();
    auto * m = llama_model_load_from_file(v[1], llama_model_default_params()); if (!m) return 2;
    auto * vocab = llama_model_get_vocab(m); int N = atoi(v[4]), th = c > 5 ? atoi(v[5]) : 4;
    std::ifstream in(v[2]); std::string line; FILE * out = fopen(v[3], "wb"); int q = c > 6 ? atoi(v[6]) : 0;
    while (std::getline(in, line)) {
        std::string p = "<|start_of_role|>user<|end_of_role|>" + line + "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>";
        std::vector<llama_token> tk(p.size() + 8); int n = llama_tokenize(vocab, p.c_str(), p.size(), tk.data(), tk.size(), true, true); tk.resize(n);
        auto cp = llama_context_default_params(); cp.n_ctx = n + N + 8; cp.n_batch = 512; cp.n_threads = cp.n_threads_batch = th; cp.cb_eval = cb;
        auto * ctx = llama_init_from_model(m, cp); auto * s = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(s, llama_sampler_init_top_p(0.95f, 1)); llama_sampler_chain_add(s, llama_sampler_init_temp(0.7f)); llama_sampler_chain_add(s, llama_sampler_init_dist(7 + q));
        auto * b = llama_batch_ext_init(ctx);
        auto fill = [&](const llama_token * t, int cnt, int pos) { llama_batch_ext_clear(b); for (int i = 0; i < cnt; i++) { int k = llama_batch_ext_add_token(b, 0, t[i]); llama_pos ps = pos + i; llama_batch_ext_set_pos(b, k, &ps); llama_batch_ext_set_output_logits(b, k, i == cnt - 1); } };
        fill(tk.data(), n, 0); if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) return 3;
        std::string text; int w = 0;
        for (; w < N; w++) {
            llama_token t = llama_sampler_sample(s, ctx, -1); if (llama_vocab_is_eog(vocab, t)) break;
            char buf[256]; int r = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true); if (r > 0) text.append(buf, r);
            got.clear(); fill(&t, 1, n + w); if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) return 3;
            for (auto & [il, ids] : got) { int32_t h[5] = {q, w, t, il, (int) ids.size()}; fwrite(h, 4, 5, out); fwrite(ids.data(), 4, ids.size(), out); }
        }
        fflush(out); printf("prompt %d: %d words, %zu layers | %.90s\n", q, w, got.size(), text.c_str()); fflush(stdout);
        llama_batch_ext_free(b); llama_sampler_free(s); llama_free(ctx); q++;
    }
    fclose(out);
}

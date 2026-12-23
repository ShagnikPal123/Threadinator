"""Collect input statistics of every layer of the ORIGINAL model. usage: python hess.py MODEL.gguf TEXT_DIR OUT_DIR [mix] [n] [cap]"""
import sys, time; from lab import *
path, tdir, out = sys.argv[1:4]; mix = (sys.argv[4] if len(sys.argv) > 4 else "cal_prose,cal_code").split(","); n = int(sys.argv[5]) if len(sys.argv) > 5 else 128; cap = float(sys.argv[6]) if len(sys.argv) > 6 else 0
os.makedirs(out, exist_ok=True); M = Model(path); x = M.w["token_embd"][calib(path, tdir, n, mix=mix)]; t = time.time()
for i in range(M.L):
    H, x = M.stats(i, x, M.w, cap=cap); torch.save({k: v.clone() for k, v in H.items()}, f"{out}/{i}.pt"); print(i, round(time.time() - t), flush=True)
h = M.norm(x, "output_norm", M.w).flatten(0, 1); torch.save({"h": h.T @ h / len(h)}, f"{out}/out.pt")

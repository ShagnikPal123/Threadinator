"""How early does a layer already know the final word? Best case for early exit: a perfect judge that stops at the first layer whose guess equals the final one. usage: exit.py MODEL TEXTDIR"""
import sys, torch, torch.nn.functional as F
from skip import *
M = Skip(sys.argv[1]); head = M.w.get("output", M.w["token_embd"]); W = weights(M, "orig", "")
for n in NAMES:
    ids = tokens(sys.argv[1], f"{sys.argv[2]}/test_{n}.txt")[:4 * S].view(4, S); x = M.w["token_embd"][ids]; g = []
    for i in range(M.L): x = M.block(i, x, W); g.append(torch.cat([F.linear(M.norm(b[S // 2:], "output_norm", M.w), head).argmax(-1) for b in x]))
    g = torch.stack(g); eq = g == g[-1]; first = eq.float().argmax(0) + 1; stay = M.L - eq.flip(0).float().cumprod(0).sum(0) + 1
    print(n, "agree with the final word after layer:", {i + 1: round(eq[i].float().mean().item(), 2) for i in range(3, M.L, 4)}, f"| perfect judge reads {first.float().mean()/M.L:.0%} of the layers, guess settled for good after {stay.mean()/M.L:.0%}", flush=True)

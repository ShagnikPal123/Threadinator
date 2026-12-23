"""Add two statistics folders, each scaled to the same total. The word-table statistics come from the first. usage: python mix.py RAW CAPPED OUT"""
import glob, os, sys, torch
a, b, o = sys.argv[1:]; os.makedirs(o, exist_ok=True)
for f in glob.glob(a + "/[0-9]*.pt"):
    x, y = torch.load(f), torch.load(f"{b}/{os.path.basename(f)}"); torch.save({k: x[k] / x[k].trace() + y[k] / y[k].trace() for k in x}, f"{o}/{os.path.basename(f)}")
torch.save(torch.load(a + "/out.pt"), o + "/out.pt")

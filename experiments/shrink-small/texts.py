"""Build calibration and test texts. Calibration never overlaps the tests.
usage: python texts.py DOWNLOAD_DIR OUT_DIR
Calibration: ABC science news + US state-of-the-union speeches + Python standard library.
Tests: Reuters news (prose), Rust source (code in a language calibration never saw), Hamlet (old literary English)."""
import glob, os, random, re, sys, sysconfig
D, O = sys.argv[1:]
rd = lambda f: open(f, errors="ignore").read()
C = D + "/nltk/x/lib/nltk_data/corpora/"
one = lambda s: re.sub(r"[ \t]+\n", "\n", s)
random.seed(0)
os.makedirs(O, exist_ok=True)
news = sorted(glob.glob(C + "reuters/test/*")); random.shuffle(news)
rust = sorted(f for f in glob.glob(D + "/rust/**/*.rs", recursive=True)); random.shuffle(rust)
py = sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/*.py")); random.shuffle(py)
su = sorted(glob.glob(C + "state_union/*.txt")); random.shuffle(su)
w = lambda n, s: (open(f"{O}/{n}.txt", "w").write(s), print(n, len(s)))
w("test_news", one("\n\n".join(rd(f) for f in news if len(rd(f)) > 1500))[:400000])
w("test_rust", one("\n\n".join(rd(f) for f in rust if len(rd(f)) > 3000))[:400000])
w("test_hamlet", one(rd(C + "gutenberg/shakespeare-hamlet.txt")))
w("cal_prose", one(rd(C + "abc/science.txt")[:600000] + "\n\n".join(rd(f) for f in su[:20])))
w("cal_code", one("\n\n".join(rd(f) for f in py if len(rd(f)) > 3000))[:1200000])
a, b, n = rd(f"{O}/cal_prose.txt"), rd(f"{O}/cal_code.txt"), 2000              # the same two sources, interleaved, for llama-imatrix
w("cal_mix", "\n".join(a[i*n*4:i*n*4+n] + "\n" + b[i*n*4:i*n*4+n] for i in range(70)))

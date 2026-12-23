"""Final test texts, opened only for the last comparison: spoken fragments (webtext 'overheard'), Rust from a crate not used before, Moby Dick.
usage: python texts2.py DOWNLOAD_DIR OUT_DIR   (files keep the names score.py expects)"""
import glob, os, random, sys
D, O = sys.argv[1:]; C = D + "/nltk/x/lib/nltk_data/corpora/"; os.makedirs(O, exist_ok=True); rd = lambda f: open(f, errors="ignore").read(); random.seed(5)
rs = sorted(glob.glob(D + "/rust2/**/*.rs", recursive=True)); random.shuffle(rs)
for n, s in dict(news=rd(C + "webtext/overheard.txt")[20000:220000], rust="\n\n".join(rd(f) for f in rs if len(rd(f)) > 3000)[:300000], hamlet=rd(C + "gutenberg/melville-moby_dick.txt")[100000:300000]).items(): open(f"{O}/test_{n}.txt", "w").write(s); print(n, len(s))

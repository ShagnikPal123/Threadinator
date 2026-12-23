"""Keep every message in SQLite, and pick the exact old messages that fit a question, inside a token budget.
Standard library only (needs SQLite with FTS5). The same idea ports to Rust with rusqlite."""
import re, sqlite3

STOP = set("a an the and or but if of to in on at for from by with about as is are was were be been am do does did have has had "
           "i you he she it we they me him her us them my your his its our their this that these those what which who whom whose "
           "when where why how not no so can could would should will shall may might must s t d ll m re ve than then there here".split())

def cost(text): return len(text) // 4 + 4                       # rough token count, 4 letters per token plus the label

class Chat:
    """turns: list of (date, speaker, text). Position in the list is the address of a message."""
    def __init__(self, turns, vectors=None):
        self.turns, self.vec = turns, vectors
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("create virtual table t using fts5(speaker, body, tokenize='porter unicode61')")
        self.db.executemany("insert into t(rowid,speaker,body) values(?,?,?)", [(i, s, x) for i, (_, s, x) in enumerate(turns)])
    def line(self, i): d, s, x = self.turns[i]; return f"{s}: {x}"
    def words(self, q, n=200):
        """BM25 over messages. Returns addresses, best first."""
        w = [x for x in dict.fromkeys(re.findall(r"\w+", q.lower())) if x not in STOP]
        if not w: return []
        m = " OR ".join(f'"{x}"' for x in w)
        return [r[0] for r in self.db.execute("select rowid from t where t match ? order by bm25(t,1.0,1.0) limit ?", (m, n))]
    def meaning(self, qv, n=200):
        import numpy as np
        return [int(i) for i in np.argsort(-(self.vec @ qv))[:n]]
    def rank(self, q, qv=None):
        a = self.words(q)
        if qv is None: return a
        s = {}                                                  # reciprocal rank fusion, the usual constant 60
        for r in (a, self.meaning(qv)):
            for k, i in enumerate(r): s[i] = s.get(i, 0) + 1 / (60 + k)
        return sorted(s, key=lambda i: -s[i])
    def recent(self, budget):
        used, i = 0, len(self.turns)
        while i and used + cost(self.line(i - 1)) <= budget: i -= 1; used += cost(self.line(i))
        return i                                                # first message that is kept
    def pick(self, q, budget, before, near=1, qv=None):
        """Best messages older than `before`, each with its neighbours, until the budget is full."""
        got, used = set(), 0
        for i in self.rank(q, qv):
            if i >= before: continue
            for j in [i] + [i + k * s for k in range(1, near + 1) for s in (1, -1)]:
                if 0 <= j < before and j not in got:
                    c = cost(self.line(j))
                    if used + c <= budget: got.add(j); used += c
            if used > budget - 20: break
        return sorted(got)
    def show(self, idx):
        """Old messages in time order, dated, with a mark where something was left out."""
        out, last, day = [], None, None
        for i in idx:
            if last is not None and i != last + 1: out.append("[...]")
            if self.turns[i][0] != day: day = self.turns[i][0]; out.append(f"[{day}]")
            out.append(self.line(i)); last = i
        return "\n".join(out)

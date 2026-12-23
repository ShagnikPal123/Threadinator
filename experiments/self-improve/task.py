"""Arithmetic task: generator, prompt and checker. Shared by builder and judge (judge keeps its own copy)."""
import random, re
KINDS = ("sub3", "mul31", "add4")

def make(rng, kind):
    if kind == "sub3":
        a, b = rng.randint(100, 999), rng.randint(100, 999); return f"{a}-{b}", a - b
    if kind == "mul31":
        a, b = rng.randint(100, 999), rng.randint(2, 9); return f"{a}*{b}", a * b
    a, b = rng.randint(1000, 9999), rng.randint(1000, 9999); return f"{a}+{b}", a + b

def problems(seed, n, weights=None):
    rng = random.Random(seed)
    w = [weights.get(k, 1.0) for k in KINDS] if weights else [1, 1, 1]
    out = []
    for _ in range(n):
        k = rng.choices(KINDS, weights=w)[0]
        q, a = make(rng, k); out.append((k, q, a))
    return out

def prompt(tok, q):
    return tok.apply_chat_template([{"role": "user", "content": f"Compute {q}. Answer in the form {q}=N."}],
                                   tokenize=False, add_generation_prompt=True)

def answer_of(text):
    line = text.strip().split("\n")[0].replace(",", "")
    n = re.findall(r"-?\d+", line)
    return n[-1] if n else None

def correct(text, a):
    return answer_of(text) == str(a)

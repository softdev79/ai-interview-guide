"""
Cosine vs dot product vs L2: see the ranking flip, and see normalisation make them agree.
Run: python similarity_demo.py   (numpy only)

Exercise: before running, predict which doc each metric ranks first.
"""
import numpy as np


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def dot(a, b):
    return float(a @ b)


def l2(a, b):
    return float(np.linalg.norm(a - b))


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rank(query, docs, names, fn, higher_is_better=True):
    scores = [fn(query, d) for d in docs]
    order = np.argsort(scores)[::-1] if higher_is_better else np.argsort(scores)
    return [(names[i], round(scores[i], 3)) for i in order]


query = np.array([1.0, 1.0])
docs = np.array([
    [1.0, 1.0],   # d1: exact same direction, small magnitude
    [5.0, 3.0],   # d2: slightly off direction, LARGE magnitude (e.g. a long document)
    [0.2, 0.9],   # d3: more off direction, small
])
names = ["d1 (same dir, short)", "d2 (close dir, long)", "d3 (off dir, short)"]

print("=== RAW (unnormalised) vectors ===")
print("cosine :", rank(query, docs, names, cosine))
print("dot    :", rank(query, docs, names, dot))
print("L2     :", rank(query, docs, names, l2, higher_is_better=False))
print("-> dot product prefers d2 because of its magnitude; cosine prefers d1 (angle only).\n")

qn, dn = normalize(query), normalize(docs)
print("=== L2-NORMALISED vectors ===")
print("cosine :", rank(qn, dn, names, cosine))
print("dot    :", rank(qn, dn, names, dot))
print("L2     :", rank(qn, dn, names, l2, higher_is_better=False))
print("-> all three agree.\n")

# Verify the identity ||a-b||^2 = 2 - 2cos(a,b) on unit vectors
a, b = dn[0], dn[2]
print(f"||a-b||^2 = {np.linalg.norm(a - b) ** 2:.4f}   2-2cos = {2 - 2 * cosine(a, b):.4f}  (identical)\n")

# Same experiment at realistic scale: random 768-d "embeddings" with varying norms
rng = np.random.default_rng(0)
N, d = 1000, 768
X = rng.normal(size=(N, d)) * rng.uniform(0.5, 3.0, size=(N, 1))  # vary norms like length bias
q = rng.normal(size=d)
top_dot = set(np.argsort(X @ q)[::-1][:10])
top_cos = set(np.argsort(normalize(X) @ normalize(q))[::-1][:10])
print(f"768-d, 1000 docs with varying norms: top-10 overlap dot vs cosine = {len(top_dot & top_cos)}/10")
Xn = normalize(X)
top_dot_n = set(np.argsort(Xn @ q)[::-1][:10])
print(f"after normalising docs:                top-10 overlap dot vs cosine = {len(top_dot_n & top_cos)}/10")
print("(the query's own norm never changes a ranking; only the document norms matter)")

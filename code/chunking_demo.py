"""
Four chunkers from scratch: fixed, sliding window, recursive, semantic.
Run: python chunking_demo.py   (numpy only; "tokens" = whitespace words for simplicity)

Exercise (Day 4): add a markdown_header_chunker(text) that splits on '#' headers and
attaches the header path as metadata. Do it without looking anything up.
"""
import re
import zlib
import numpy as np

SAMPLE = """# Refund Policy

Customers may request a refund within 30 days of purchase. Refunds are issued to the original payment method. Processing takes 5 to 7 business days.

## EU Customers

EU customers have a statutory 14-day withdrawal right in addition to our policy. Digital goods that have been downloaded are excluded from withdrawal.

# Shipping

We ship to 40 countries. Standard shipping takes 3 to 5 days. Express shipping is available for an additional fee. Tracking numbers are emailed once the order ships.

# Account Security

Enable two-factor authentication from the settings page. We never ask for your password by email. Report phishing attempts to security@example.com."""


# ---------- 1. Fixed-size ----------
def fixed_chunker(text, size=30):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


# ---------- 2. Sliding window ----------
def sliding_window_chunker(text, size=30, overlap=8):
    assert overlap < size
    words = text.split()
    step = size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
    return chunks


# ---------- 3. Recursive (paragraph -> line -> sentence -> word) ----------
SEPARATORS = ["\n\n", "\n", ". ", " "]


def recursive_chunker(text, max_words=30, seps=SEPARATORS):
    if len(text.split()) <= max_words:
        return [text.strip()] if text.strip() else []
    if not seps:
        return fixed_chunker(text, max_words)
    sep, rest = seps[0], seps[1:]
    parts = [p for p in text.split(sep) if p.strip()]
    chunks, current = [], ""
    for part in parts:
        candidate = (current + sep + part) if current else part
        if len(candidate.split()) <= max_words:
            current = candidate                  # greedily merge small pieces
        else:
            if current:
                chunks.append(current.strip())
            if len(part.split()) > max_words:    # piece itself too big -> recurse with finer separator
                chunks.extend(recursive_chunker(part, max_words, rest))
                current = ""
            else:
                current = part
    if current:
        chunks.append(current.strip())
    return chunks


# ---------- 4. Semantic (split where adjacent-sentence similarity drops) ----------
def toy_embed(sentence, dim=256):
    """Stand-in for a real embedding model: hashed bag of words, L2-normalised.
    Swap for sentence-transformers / OpenAI embeddings in real use."""
    v = np.zeros(dim)
    for w in re.findall(r"[a-z0-9]+", sentence.lower()):
        v[zlib.crc32(w.encode()) % dim] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


def semantic_chunker(text, percentile=70, max_words=60):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    embs = np.array([toy_embed(s) for s in sentences])
    sims = np.array([embs[i] @ embs[i + 1] for i in range(len(embs) - 1)])  # cosine (normalised)
    distances = 1 - sims
    threshold = np.percentile(distances, percentile)
    chunks, current = [], [sentences[0]]
    for i, dist in enumerate(distances):
        nxt = sentences[i + 1]
        too_big = len(" ".join(current + [nxt]).split()) > max_words
        if dist > threshold or too_big:          # topic shift (or size guard) -> new chunk
            chunks.append(" ".join(current))
            current = [nxt]
        else:
            current.append(nxt)
    chunks.append(" ".join(current))
    return chunks


def show(name, chunks):
    print(f"\n===== {name}: {len(chunks)} chunks =====")
    for i, c in enumerate(chunks):
        preview = c.replace("\n", " ")
        print(f"[{i}] ({len(c.split())} words) {preview[:110]}{'...' if len(preview) > 110 else ''}")


if __name__ == "__main__":
    show("FIXED size=30", fixed_chunker(SAMPLE))
    show("SLIDING size=30 overlap=8", sliding_window_chunker(SAMPLE))
    show("RECURSIVE max=30", recursive_chunker(SAMPLE))
    show("SEMANTIC (toy embeddings)", semantic_chunker(SAMPLE))
    print("\nObserve: FIXED cuts mid-sentence ('...within 30 days of | purchase'); SLIDING duplicates text;"
          "\nRECURSIVE keeps paragraphs intact; SEMANTIC groups by topic (quality depends on the embedder).")
    words = len(SAMPLE.split())
    print(f"\nCost of overlap: {words} words -> fixed={len(fixed_chunker(SAMPLE))} chunks, "
          f"sliding={len(sliding_window_chunker(SAMPLE))} chunks (~size/(size-overlap) = {30/22:.2f}x)")

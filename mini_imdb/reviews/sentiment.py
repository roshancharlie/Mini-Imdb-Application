"""Review sentiment: TF-IDF + logistic regression (scripts/train_sentiment.py), run with numpy/scipy only."""
import re
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from mini_imdb.data.catalog import ROOT

MODEL = ROOT / 'data' / 'models' / 'sentiment.npz'
_TOKEN = re.compile(r'(?u)\b\w\w+\b')  # sklearn's default token pattern
# contrast words split too: "the acting was wooden but the music was lovely" holds two opinions
_CLAUSE = re.compile(r'(?<=[.!?])\s+|[;\n]|\b(?:but|however|although|though|whereas|while|yet)\b', re.I)
ASPECTS = {name: re.compile(rf'\b(?:{words})\b', re.I) for name, words in {
    'acting': 'act(?:ing|ed|or|ors|ress|resses)|performances?|cast(?:ing)?|portray(?:al|ed|s)?',
    'story': 'story(?:line|telling)?|stories|plot(?:s|line)?|script|writing|screenplay|dialogues?|characters?|ending|twists?',
    'visuals': 'visuals?|visually|cinematography|effects|cgi|animation|photography|scenery|costumes?|camera ?work',
    'music': 'music(?:al)?|score|soundtrack|songs?',
    'pacing': 'pacing|paced?|slow|drag(?:s|ged|ging)?|rushed|tedious|too long|runtime|length(?:y)?',
}.items()}


@lru_cache(maxsize=1)
def _model():
    z = np.load(MODEL)  # allow_pickle stays False
    return {t: i for i, t in enumerate(z['terms'].tolist())}, z['idf'], z['coef'], float(z['intercept'])


def transform(texts: list[str]) -> csr_matrix:
    """Same as TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True) with the saved vocabulary and idf."""
    vocab, idf, _, _ = _model()
    data, cols, ptr = [], [], [0]
    for text in texts:
        words = _TOKEN.findall(text.replace('<br />', ' ').lower())
        counts = {}
        for gram in words + [f'{a} {b}' for a, b in zip(words, words[1:])]:
            j = vocab.get(gram)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        idx = np.fromiter(counts, dtype=np.int64, count=len(counts))
        val = (1 + np.log(np.fromiter(counts.values(), dtype=np.float64, count=len(counts)))) * idf[idx]
        data.append(val / (np.linalg.norm(val) or 1))
        cols.append(idx)
        ptr.append(ptr[-1] + len(idx))
    if not texts:
        return csr_matrix((0, len(idf)))
    return csr_matrix((np.concatenate(data), np.concatenate(cols), ptr), shape=(len(texts), len(idf)))


def _positive(texts: list[str]) -> np.ndarray:
    _, _, coef, intercept = _model()
    return 1 / (1 + np.exp(-(transform(texts) @ coef + intercept)))


def predict(texts: list[str]) -> list[tuple[str, float]]:
    """(label, probability of that label) per text."""
    return [('Positive', float(p)) if p >= .5 else ('Negative', float(1 - p)) for p in _positive(list(texts))]


def aspects(text: str) -> dict[str, tuple[str, float]]:
    """Only the aspects the text mentions, each scored on the clauses that mention it."""
    clauses = [c.strip() for c in _CLAUSE.split(text.replace('<br />', ' ')) if c and c.strip()]
    probs = _positive(clauses)
    out = {}
    for name, pattern in ASPECTS.items():
        hit = [p for c, p in zip(clauses, probs) if pattern.search(c)]
        if hit:
            p = float(np.mean(hit))
            out[name] = ('Positive', p) if p >= .5 else ('Negative', 1 - p)
    return out


def split_reviews(reviews: list[str], n: int = 3) -> tuple[list[dict], list[dict]]:
    """The n most helpful positive and negative reviews, as dicts {text, prob, aspects}.
    Ranked by confidence, scaled down for reviews under 60 words so one-liners do not win."""
    texts = list(dict.fromkeys(reviews))
    sides = {'Positive': [], 'Negative': []}
    for text, (label, prob) in zip(texts, predict(texts)):
        sides[label].append((prob * min(1, len(text.split()) / 60), prob, text))
    return tuple([{'text': t, 'prob': p, 'aspects': aspects(t)} for _, p, t in sorted(sides[s], reverse=True)[:n]]
                 for s in ('Positive', 'Negative'))

"""Distil two heavy teachers into TF-IDF + logistic regression, written to data/models/sentiment.npz.

    python -m scripts.train_sentiment          # torch is needed here only, never by the app

Teachers label text from IMDb's *unsupervised* split (texts also found in the test split are dropped):
  whole reviews -> roberta-base trained on IMDb train     (stronger than the student on long reviews)
  sentences     -> distilbert trained on SST-2 train      (stronger than the student on short text)
Labels are cached in data/raw/teacher/, so an interrupted run resumes. Uses a GPU when torch sees one.
"""
import json
import re
import time

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from mini_imdb.data.catalog import ROOT

CACHE = ROOT / 'data' / 'raw' / 'teacher'
MODELS = ROOT / 'data' / 'models'
# name: (model, tokenizer, minutes of labelling at most)
TEACHERS = {'reviews': ('aychang/roberta-base-imdb', 'FacebookAI/roberta-base', 28),
            'sentences': ('distilbert/distilbert-base-uncased-finetuned-sst-2-english',) * 2 + (14,)}
CHUNK = {'reviews': 512, 'sentences': 4096}
SENTENCES = 120_000
PLAIN = 'gold only (IMDb train)'


def hf(repo: str, file: str) -> pd.DataFrame:
    df = pd.read_parquet(hf_hub_download(repo, file, repo_type='dataset'))
    if 'text' in df:
        df['text'] = df['text'].str.replace('<br />', ' ')
    return df.rename(columns={'sentence': 'text'})


def imdb(split: str) -> pd.DataFrame:
    return hf('stanfordnlp/imdb', f'plain_text/{split}-00000-of-00001.parquet')


def sst2(split: str) -> pd.DataFrame:
    return hf('stanfordnlp/sst2', f'data/{split}-00000-of-00001.parquet')


def pools() -> dict[str, list[str]]:
    """Unlabelled text for each teacher, from disjoint unsupervised reviews."""
    test = set(imdb('test').text)
    every = imdb('unsupervised').sample(frac=1, random_state=0)['text'].tolist()
    texts = [t for t in every if t not in test]
    print(f'dropped {len(every) - len(texts)} unsupervised reviews that are also in the test split', flush=True)
    sentences = [s for t in texts[30000:] for s in re.split(r'(?<=[.!?])\s+', t) if 3 <= len(s.split()) <= 60]
    return {'reviews': texts[:30000], 'sentences': sentences[:SENTENCES]}


def teacher(kind: str):
    """texts -> P(positive) array."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(8)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    name, tok_name, _ = TEACHERS[kind]
    tok = AutoTokenizer.from_pretrained(tok_name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval().to(device)
    if device == 'cuda':
        model.half()
    size = 64 if device == 'cuda' else 16

    def probs(texts: list[str]) -> np.ndarray:
        ids = [tok(t, add_special_tokens=False, verbose=False)['input_ids'] for t in texts]
        ids = [x if len(x) <= 254 else x[:64] + x[-190:] for x in ids]  # head + tail: the verdict is often last
        order = np.argsort([len(x) for x in ids])
        p = np.zeros(len(texts))
        with torch.inference_mode():
            for i in range(0, len(texts), size):
                rows = order[i:i + size]
                batch = tok.pad({'input_ids': [[tok.cls_token_id] + ids[j] + [tok.sep_token_id] for j in rows]},
                                return_tensors='pt').to(device)
                p[rows] = model(**batch).logits.float().softmax(-1)[:, 1].cpu().numpy()
        return p
    return probs


def label(kind: str, texts: list[str]) -> pd.DataFrame:
    """Teacher P(positive) for as many texts, in order, as the time budget allows."""
    done = sorted(CACHE.glob(f'{kind}_*.parquet'))
    if not (CACHE / f'{kind}.done').exists():
        probs = teacher(kind)
        CACHE.mkdir(parents=True, exist_ok=True)
        start, size = time.time(), CHUNK[kind]
        for n in range(len(done), -(-len(texts) // size)):
            if time.time() - start > TEACHERS[kind][2] * 60:
                break
            chunk = texts[n * size:(n + 1) * size]
            pd.DataFrame({'text': chunk, 'p': probs(chunk)}).to_parquet(CACHE / f'{kind}_{n:04d}.parquet', index=False)
            print(f'{kind}: {n * size + len(chunk)} labelled, {(time.time() - start) / 60:.1f} min', flush=True)
        (CACHE / f'{kind}.done').touch()
    return pd.concat([pd.read_parquet(f) for f in sorted(CACHE.glob(f'{kind}_*.parquet'))], ignore_index=True)


def teacher_accuracy(test: dict[str, pd.DataFrame]) -> dict:
    """Each teacher on the same full test sets as the student (cached)."""
    path = CACHE / 'accuracy.json'
    if not path.exists():
        out = {}
        for kind in TEACHERS:
            probs = teacher(kind)
            out[kind] = {'model': TEACHERS[kind][0],
                         **{k: float(np.mean((probs(d.text.tolist()) > .5) == d.label)) for k, d in test.items()}}
            print('teacher', kind, out[kind], flush=True)
        path.write_text(json.dumps(out, indent=1))
    return json.loads(path.read_text())


def fit(vec, gold: pd.DataFrame, soft: pd.DataFrame | None, C: float, alpha: float) -> LogisticRegression:
    """Soft labels enter as two weighted copies of each row: positive with weight p, negative with 1 - p."""
    x, y, w = [], [], []
    if len(gold):
        x, y, w = [vec.transform(gold.text)], [gold.label.to_numpy()], [np.ones(len(gold))]
    if soft is not None:
        rows = vec.transform(soft.text)
        x += [rows, rows]
        y += [np.ones(len(soft), dtype=int), np.zeros(len(soft), dtype=int)]
        w += [alpha * soft.p.to_numpy(), alpha * (1 - soft.p.to_numpy())]
    return LogisticRegression(C=C, solver='liblinear').fit(vstack(x).tocsr(), np.concatenate(y),
                                                           sample_weight=np.concatenate(w))


def boot_diff(a: np.ndarray, b: np.ndarray) -> list[float]:
    """95% paired bootstrap interval of accuracy(a) - accuracy(b), from per-example correctness."""
    d = a.astype(float) - b
    rng = np.random.default_rng(0)
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5]).tolist()


def vectorize(gold: pd.DataFrame, pool: pd.DataFrame | None) -> TfidfVectorizer:
    """Fitted on the variant's own training text, so a large pool cannot crowd out a baseline's vocabulary."""
    texts = [d.text for d in (gold, pool) if d is not None and len(d)]
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000, sublinear_tf=True).fit(pd.concat(texts))


def trigrams(text: str) -> set[tuple]:
    w = text.lower().split()
    return set(zip(w, w[1:], w[2:]))


def build_variants(soft: dict[str, pd.DataFrame]) -> tuple[dict, tuple[pd.DataFrame, pd.DataFrame]]:
    """(variants to compare, the two dev sets), from gold rows and the teacher-labelled pools."""
    gold = imdb('train').sample(frac=1, random_state=0).reset_index(drop=True)
    short = sst2('train')[['text', 'label']].sample(frac=1, random_state=0)
    dev, train = gold.iloc[:5000], gold.iloc[5000:]
    short_dev, short_train = short.iloc[:3000], short.iloc[3000:]
    # SST-2 train repeats phrases of the same sentence: drop any row sharing a word 3-gram with the dev rows
    seen = set().union(*map(trigrams, short_dev.text))
    short_train = short_train[~(short_train.text.isin(set(short_dev.text))
                                | short_train.text.map(lambda t: bool(trigrams(t) & seen)))]
    print(f'SST-2 train rows kept: {len(short_train)} of {len(short) - 3000}', flush=True)

    both = pd.concat([soft['reviews'], soft['sentences']])
    extra = 'gold + SST-2 train, no teacher'
    # name: (gold rows for tuning, gold rows for the final fit, soft rows, same setup without a teacher)
    mixed = (pd.concat([train, short_train]), pd.concat([gold, short_train]))
    variants = {
        PLAIN: (train, gold, None, PLAIN),
        'gold + distilled reviews': (train, gold, soft['reviews'], PLAIN),
        'gold + distilled sentences': (train, gold, soft['sentences'], PLAIN),
        'gold + distilled both': (train, gold, both, PLAIN),
        'distilled only': (train.iloc[:0], train.iloc[:0], both, PLAIN),
        extra: (*mixed, None, extra),
        'gold + SST-2 train + distilled both': (*mixed, both, extra),
    }
    return variants, (dev, short_dev)


def train_variants(variants: dict, dev_sets, test: dict) -> tuple[dict, dict, dict]:
    """Tune C and alpha on dev, refit on all gold rows: (results, per-example correctness, (vectorizer, model))."""
    results, correct, models = {}, {}, {}
    for name, (tune_gold, full_gold, pool, _) in variants.items():
        vec = vectorize(tune_gold, pool)
        scores = {}
        for C in (1, 4, 16):
            for alpha in ((0.1, 0.5, 1.5) if pool is not None and len(tune_gold) else (1,)):
                m = fit(vec, tune_gold, pool, C, alpha)
                # long and short text count equally: the app gets both
                scores[C, alpha] = np.mean([m.score(vec.transform(d.text), d.label) for d in dev_sets])
        C, alpha = max(scores, key=scores.get)
        vec = vectorize(full_gold, pool)
        models[name] = vec, fit(vec, full_gold, pool, C, alpha)
        correct[name] = {k: models[name][1].predict(vec.transform(v.text)) == v.label.to_numpy() for k, v in test.items()}
        results[name] = {'C': C, 'alpha': alpha, 'dev': float(scores[C, alpha]),
                         **{k: float(c.mean()) for k, c in correct[name].items()}}
        print(name, results[name], flush=True)
    return results, correct, models


def add_intervals(variants: dict, results: dict, correct: dict, test: dict):
    """Add to each result its paired interval against the same setup without a teacher."""
    for name, r in results.items():
        base = variants[name][3]
        r['baseline'] = base
        for k in test:
            r[f'{k}_ci'] = boot_diff(correct[name][k], correct[base][k])


def seed_runs(variants: dict, results: dict, best: str, test: dict) -> dict:
    # 2 seeds: refit on a different random 80% of the gold rows and of the labelled pool
    distilled = max((n for n in list(variants)[1:4]), key=lambda n: results[n]['dev'])
    seeds = {}
    for name in dict.fromkeys([PLAIN, distilled, 'distilled only', best]):
        _, full_gold, pool, _ = variants[name]
        for seed in (1, 2):
            g = full_gold.sample(frac=0.8, random_state=seed)
            p = None if pool is None else pool.sample(frac=0.8, random_state=seed)
            vec = vectorize(g, p)
            m = fit(vec, g, p, results[name]['C'], results[name]['alpha'])
            seeds.setdefault(name, []).append(
                {k: float(m.score(vec.transform(v.text), v.label)) for k, v in test.items()})
        print('seeds', name, seeds[name], flush=True)
    return seeds


def export(vec: TfidfVectorizer, m: LogisticRegression, report: dict):
    """The model as plain arrays, and the training report next to it."""
    MODELS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODELS / 'sentiment.npz', terms=np.array(vec.get_feature_names_out().tolist()),
                        idf=vec.idf_.astype(np.float32), coef=m.coef_[0].astype(np.float32),
                        intercept=np.float64(m.intercept_[0]))
    (MODELS / 'sentiment_train.json').write_text(json.dumps(report, indent=1))


def main():
    soft = {kind: label(kind, texts) for kind, texts in pools().items()}
    test = {'imdb_test': imdb('test'), 'sst2_val': sst2('validation')}
    teachers = teacher_accuracy(test)
    variants, dev_sets = build_variants(soft)
    results, correct, models = train_variants(variants, dev_sets, test)
    add_intervals(variants, results, correct, test)
    best = max(variants, key=lambda n: results[n]['dev'])  # chosen on dev only, never on test
    seeds = seed_runs(variants, results, best, test)
    export(*models[best], {'shipped': best, 'labelled': {k: len(v) for k, v in soft.items()}, 'teachers': teachers,
                           'variants': results, 'seeds_80pct': seeds})
    print('shipped:', best)


if __name__ == '__main__':
    main()

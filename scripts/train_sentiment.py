"""Distil two heavy teachers into TF-IDF + logistic regression, written to data/models/sentiment.npz.

    python -m scripts.train_sentiment          # torch is needed here only, never by the app

Teachers label text from IMDb's *unsupervised* split (never the test split):
  whole reviews -> roberta-base trained on IMDb train     (stronger than the student on long reviews)
  sentences     -> distilbert trained on SST-2 train      (stronger than the student on short text)
Labels are cached in data/raw/teacher/, so an interrupted run resumes. Every variant shares one vectorizer.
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
# name: (model, tokenizer, minutes of CPU labelling)
TEACHERS = {'reviews': ('aychang/roberta-base-imdb', 'FacebookAI/roberta-base', 28),
            'sentences': ('distilbert/distilbert-base-uncased-finetuned-sst-2-english',) * 2 + (14,)}
CHUNK = {'reviews': 128, 'sentences': 1024}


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
    texts = imdb('unsupervised').sample(frac=1, random_state=0)['text'].tolist()
    sentences = [s for t in texts[20000:] for s in re.split(r'(?<=[.!?])\s+', t) if 3 <= len(s.split()) <= 60]
    return {'reviews': texts[:20000], 'sentences': sentences}


def label(kind: str, texts: list[str]) -> pd.DataFrame:
    """Teacher P(positive) for as many texts, in order, as the time budget allows."""
    done = sorted(CACHE.glob(f'{kind}_*.parquet'))
    if not (CACHE / f'{kind}.done').exists():
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(8)
        name, tok_name, minutes = TEACHERS[kind]
        tok = AutoTokenizer.from_pretrained(tok_name)
        model = AutoModelForSequenceClassification.from_pretrained(name).eval()
        CACHE.mkdir(parents=True, exist_ok=True)
        start, size = time.time(), CHUNK[kind]
        for n in range(len(done), len(texts) // size):
            if time.time() - start > minutes * 60:
                break
            chunk = texts[n * size:(n + 1) * size]
            ids = [tok(t, add_special_tokens=False, verbose=False)['input_ids'] for t in chunk]
            ids = [x if len(x) <= 254 else x[:64] + x[-190:] for x in ids]  # head + tail: the verdict is often last
            order = np.argsort([len(x) for x in ids])
            p = np.zeros(size)
            with torch.inference_mode():
                for i in range(0, size, 16):
                    rows = order[i:i + 16]
                    batch = tok.pad({'input_ids': [[tok.cls_token_id] + ids[j] + [tok.sep_token_id] for j in rows]},
                                    return_tensors='pt')
                    p[rows] = model(**batch).logits.softmax(-1)[:, 1].numpy()
            pd.DataFrame({'text': chunk, 'p': p}).to_parquet(CACHE / f'{kind}_{n:04d}.parquet', index=False)
            print(f'{kind}: {(n + 1) * size} labelled, {(time.time() - start) / 60:.1f} min', flush=True)
        (CACHE / f'{kind}.done').touch()
    return pd.concat([pd.read_parquet(f) for f in sorted(CACHE.glob(f'{kind}_*.parquet'))], ignore_index=True)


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


def main():
    soft = {kind: label(kind, texts) for kind, texts in pools().items()}
    gold = imdb('train').sample(frac=1, random_state=0).reset_index(drop=True)
    short = sst2('train').rename(columns={'idx': 'i'})[['text', 'label']].sample(frac=1, random_state=0)
    dev, train = gold.iloc[:5000], gold.iloc[5000:]
    short_dev, short_train = short.iloc[:3000], short.iloc[3000:]
    short_train = short_train[~short_train.text.isin(set(short_dev.text))]
    test = {'imdb_test': imdb('test'), 'sst2_val': sst2('validation')}

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000, sublinear_tf=True)
    vec.fit(pd.concat([gold.text, soft['reviews'].text, soft['sentences'].text]))
    xtest = {k: vec.transform(v.text) for k, v in test.items()}

    both = pd.concat([soft['reviews'], soft['sentences']])
    empty = train.iloc[:0]
    # name: (gold rows for tuning, gold rows for the final fit, soft rows)
    variants = {
        'gold only (IMDb train)': (train, gold, None),
        'gold + distilled reviews': (train, gold, soft['reviews']),
        'gold + distilled sentences': (train, gold, soft['sentences']),
        'gold + distilled both': (train, gold, both),
        'distilled only': (empty, empty, both),
        'control: gold + SST-2 train, no teacher': (pd.concat([train, short_train]), pd.concat([gold, short_train]), None),
        'gold + SST-2 train + distilled both': (pd.concat([train, short_train]), pd.concat([gold, short_train]), both),
    }
    results, correct, models = {}, {}, {}
    for name, (tune_gold, full_gold, pool) in variants.items():
        scores = {}
        for C in (2, 8):
            for alpha in ((0.5, 1.5) if pool is not None else (1,)):
                m = fit(vec, tune_gold, pool, C, alpha)
                # long and short text count equally: users paste both
                scores[C, alpha] = np.mean([m.score(vec.transform(d.text), d.label) for d in (dev, short_dev)])
        C, alpha = max(scores, key=scores.get)
        models[name] = m = fit(vec, full_gold, pool, C, alpha)
        correct[name] = {k: m.predict(xtest[k]) == v.label.to_numpy() for k, v in test.items()}
        results[name] = {'C': C, 'alpha': alpha, 'dev': float(scores[C, alpha]),
                         **{k: float(c.mean()) for k, c in correct[name].items()}}
        print(name, results[name], flush=True)

    base = correct['gold only (IMDb train)']
    for name, r in results.items():
        for k in test:
            r[f'{k}_vs_gold_ci'] = boot_diff(correct[name][k], base[k])

    # the best distilled variant on dev ships, unless plain gold beats it there
    candidates = [n for n, v in variants.items() if v[2] is not None or n.startswith('gold only')]
    best = max(candidates, key=lambda n: results[n]['dev'])
    # how much does the draw of the teacher-labelled pool matter?
    resamples = []
    pool = variants[best][2]
    if pool is not None:
        for seed in (1, 2):
            m = fit(vec, variants[best][1], pool.sample(frac=0.8, random_state=seed), results[best]['C'],
                    results[best]['alpha'])
            resamples.append({k: float(np.mean(m.predict(xtest[k]) == v.label)) for k, v in test.items()})

    MODELS.mkdir(parents=True, exist_ok=True)
    m = models[best]
    np.savez_compressed(MODELS / 'sentiment.npz', terms=np.array(vec.get_feature_names_out().tolist()),
                        idf=vec.idf_.astype(np.float32), coef=m.coef_[0].astype(np.float32),
                        intercept=np.float64(m.intercept_[0]))
    (MODELS / 'sentiment_train.json').write_text(json.dumps(
        {'shipped': best, 'labelled': {k: len(v) for k, v in soft.items()}, 'variants': results,
         'resamples_80pct_pool': resamples}, indent=1))
    print('shipped:', best, resamples)


if __name__ == '__main__':
    main()

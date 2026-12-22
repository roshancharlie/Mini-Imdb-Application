"""Score the shipped numpy model and write eval/results_sentiment.md.

    python -m eval.eval_sentiment          # after python -m scripts.train_sentiment
"""
import json
import re
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from mini_imdb.data.catalog import ROOT, load_catalog
from mini_imdb.reviews import mood, sentiment
from scripts.train_sentiment import imdb, sst2


# the keyword baseline that the mood prototypes were compared with
LEXICON = {
    'light': 'comedy|comedian|funny|hilarious|laughs?|fun|silly|wacky|quirky|party|wedding|misadventures|antics|jokes?|'
             'playful|cheerful|pranks?',
    'tense': 'murder(?:er|ed|s)?|killer|kill(?:s|ed|ing)?|danger(?:ous)?|hunt(?:ed|s)?|escape|survive|survival|'
             'threat(?:en(?:s|ed)?)?|deadly|race|conspiracy|kidnap(?:ped|ping|s)?|terror(?:ize|ist)?s?|mysterious|chase|trapped',
    'dark': 'murder(?:er|ed|s)?|death|dead|killer|crime|criminal|violen(?:t|ce)|evil|demon(?:s|ic)?|haunt(?:ed|s|ing)?|'
            'abuse|drug|revenge|brutal|sinister|curse(?:d)?|blood|horror|war|suicide|corrupt(?:ion)?',
    'uplifting': 'inspir(?:e|es|ed|ing|ational)|dreams?|hope(?:s|ful)?|triumph|overcome(?:s)?|friendship|friends?|love|'
                 'heartwarming|journey|family|champion(?:ship)?|courage|faith|miracle|kindness|help(?:s|ing)?',
}


def mood_check() -> list[str]:
    """Which description-only score recovers the genre-derived mood labels better? Neither sees the genres."""
    from sentence_transformers import SentenceTransformer
    cat = load_catalog()
    model = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')
    desc = model.encode(cat.description.tolist(), batch_size=64, normalize_embeddings=True)
    genres = cat.genres.map(set)
    rng = np.random.default_rng(0)
    lines = ['', '# Mood', '', 'ROC AUC against genre-derived labels, from the description alone (95% paired bootstrap):', '',
             '| mood | titles | keyword lexicon | bge prototypes | bge - lexicon |', '|---|---|---|---|---|']
    for name, words in LEXICON.items():
        y = genres.map(lambda g: bool(g & mood.GENRES[name])).to_numpy()
        sims = (desc @ model.encode(mood.PROTOTYPES[name], normalize_embeddings=True).T).max(1)
        pattern = re.compile(rf'\b(?:{words})\b', re.I)
        lex = np.array([len(pattern.findall(d)) for d in cat.description])
        diff = []
        for _ in range(200):
            i = rng.integers(0, len(y), len(y))
            diff.append(roc_auc_score(y[i], sims[i]) - roc_auc_score(y[i], lex[i]))
        low, high = np.percentile(diff, [2.5, 97.5])
        lines.append(f'| {name} | {y.sum()} | {roc_auc_score(y, lex):.3f} | {roc_auc_score(y, sims):.3f} '
                     f'| [{low:+.3f}, {high:+.3f}] |')
    return lines


def main():
    info = json.loads((ROOT / 'data' / 'models' / 'sentiment_train.json').read_text())
    sentiment.predict(['warm up'])
    lines = ['# Review sentiment', '', f"Shipped: **{info['shipped']}** "
             f"({sentiment.MODEL.stat().st_size / 1e6:.1f} MB). Teacher-labelled: {info['labelled']}.", '',
             '| shipped numpy model | n | accuracy | ms/text |', '|---|---|---|---|']
    for name, df in (('IMDb test', imdb('test')), ('SST-2 validation', sst2('validation'))):
        start = time.perf_counter()
        labels = [label == 'Positive' for label, _ in sentiment.predict(df.text.tolist())]
        ms = (time.perf_counter() - start) / len(df) * 1000
        lines.append(f'| {name} | {len(df)} | {np.mean(np.array(labels) == df.label):.4f} | {ms:.2f} |')
    lines += ['', 'Teachers on the same full sets (GPU/CPU, 254 head+tail tokens):', '',
              '| teacher | labels | IMDb test | SST-2 val |', '|---|---|---|---|']
    for kind, t in info['teachers'].items():
        lines.append(f"| {t['model']} | {kind} | {t['imdb_test']:.4f} | {t['sst2_val']:.4f} |")
    lines += ['', 'Student variants (C and teacher weight picked on held-out train data, never on test; brackets are',
              'the 95% paired bootstrap of the difference from the same setup without a teacher):', '',
              '| variant | C | weight | dev | IMDb test | SST-2 val |', '|---|---|---|---|---|---|']
    for name, r in info['variants'].items():
        cells = [f"{r[k]:.4f}" + ('' if r['baseline'] == name else
                 f" [{r[k + '_ci'][0]:+.3f}, {r[k + '_ci'][1]:+.3f}]") for k in ('imdb_test', 'sst2_val')]
        lines.append(f"| {name} | {r['C']} | {r['alpha'] if 'distilled' in name else '-'} | {r['dev']:.4f} "
                     f"| {cells[0]} | {cells[1]} |")
    lines += ['', 'Two seeds (refit on random 80% of gold rows and labelled pool), IMDb test / SST-2 val:', '']
    for name, runs in info['seeds_80pct'].items():
        lines.append(f"- {name}: " + ', '.join(f"{r['imdb_test']:.4f} / {r['sst2_val']:.4f}" for r in runs))
    lines += ['', 'Not used as teachers: lvwerra/distilbert-imdb (0.900 on 500 test reviews, below the student);',
              'SiEBERT (its pooled training data includes IMDb).']
    lines += mood_check()
    (ROOT / 'eval' / 'results_sentiment.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

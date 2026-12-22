"""Score the shipped numpy model and write eval/results_sentiment.md.

    python -m eval.eval_sentiment          # after python -m scripts.train_sentiment
"""
import json
import time

import numpy as np

from mini_imdb.data.catalog import ROOT
from mini_imdb.reviews import sentiment
from scripts.train_sentiment import imdb, sst2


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
    lines += ['', 'Variants (same vectorizer; C and teacher weight picked on held-out train data; brackets are the',
              '95% paired bootstrap of the difference from gold only):', '',
              '| variant | C | weight | IMDb test | SST-2 val |', '|---|---|---|---|---|']
    for name, r in info['variants'].items():
        cells = [f"{r[k]:.4f} [{r[k + '_vs_gold_ci'][0]:+.3f}, {r[k + '_vs_gold_ci'][1]:+.3f}]"
                 for k in ('imdb_test', 'sst2_val')]
        lines.append(f"| {name} | {r['C']} | {r['alpha'] if 'distilled' in name else '-'} | {cells[0]} | {cells[1]} |")
    lines += ['', f"Shipped variant refit on two random 80% draws of the labelled pool: {info['resamples_80pct_pool']}",
              '', 'Teachers, 254 head+tail tokens, CPU under load: roberta-base-imdb 0.926 on 500 IMDb test reviews',
              '(812 ms) and 0.877 on SST-2 validation; distilbert-imdb 0.900 on the same 500 (415 ms, rejected as weaker',
              'than the student). Models trained on pooled datasets that include IMDb (SiEBERT) were not used.']
    (ROOT / 'eval' / 'results_sentiment.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

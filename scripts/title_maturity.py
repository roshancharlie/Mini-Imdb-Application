"""Maturity of the expanded titles (family / teen / adult): the known rating, else a prediction with its confidence.

    python -m scripts.title_maturity       # after scrape_wikipedia, article_facts and title_extras -> data/title_maturity.parquet

Trained on the Netflix and Prime Video ratings of data/hf/titles.parquet; scored on films outside that list by their US rating.
"""
import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from mini_imdb.data.catalog import ROOT
from scripts.article_facts import fill_gaps

LEVELS = ['family', 'teen', 'adult']
RATINGS = {**dict.fromkeys('G PG TV-G TV-Y TV-Y7 TV-Y7-FV TV-PG ALL ALL_AGES 7+'.split(), 0),
           **dict.fromkeys('PG-13 TV-14 13+ 16+ AGES_16_ 16'.split(), 1),
           **dict.fromkeys('R TV-MA 18+ NC-17 AGES_18_ X'.split(), 2)}
MIN_CONFIDENCE = 0.6  # below this the maturity stays empty; right 78% of the time above it on films outside the training list

_ADULT = re.compile(r'erotic|sexploitation|nunsploitation|^sex film|softcore', re.I)
_UNCLEAR = re.compile(r'\bsex\b|exploitation', re.I)  # 'sex comedy' covers Carry On and far stronger films: no prediction


def genre_rule(genres) -> str | None:
    """'adult' or 'unclear' where the genre says more than the model, which has called sex comedies family films."""
    if any(_ADULT.search(g) for g in genres):
        return 'adult'
    return 'unclear' if any(_UNCLEAR.search(g) for g in genres) else None


def us_level(label) -> float:
    """'PG-13' or 'MPA film rating PG-13' -> 1."""
    m = re.search(r'NC-17|PG-13|\b(?:PG|G|R|X)\b', label) if isinstance(label, str) else None
    return RATINGS[m[0]] if m else np.nan


def table(raw, pages, facts, extras, titles) -> pd.DataFrame:
    """One row per expanded title with what the model reads and any known level."""
    df = fill_gaps(raw, facts)
    linked = pages[(pages.lang == 'en') & (pages.title == pages.wikidata_id.map(raw.set_index('wikidata_id').enwiki_title))]
    text = linked.drop_duplicates('wikidata_id').set_index('wikidata_id')
    df['text'] = (df.wikidata_id.map(text.summary).fillna('') + ' ' + df.wikidata_id.map(text.plot_text).fillna('')).str.strip()
    platform = titles.dropna(subset=['wikidata_id']).drop_duplicates('wikidata_id').set_index('wikidata_id').age_rating.map(RATINGS)
    df['platform'] = df.wikidata_id.map(platform)
    extras = extras.set_index('wikidata_id').reindex(df.wikidata_id)
    df['us'], df['kind'] = extras.mpa_rating.map(us_level).to_numpy(dtype=float), extras.type_name.to_numpy()
    return df


class Model:
    def __init__(self):
        self.words = TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=60_000, stop_words='english', dtype=np.float32)
        self.labels = CountVectorizer(analyzer=list, min_df=3, dtype=np.float32)

    @staticmethod
    def _labels(df):
        decade = (df.year.astype('Float64') // 10 * 10).astype(str)
        return [[f'g:{x}' for x in g] + [f'c:{x}' for x in c] + [f'k:{k}', f'd:{d}']
                for g, c, k, d in zip(df.genres, df.countries, df.kind, decade)]

    def fit(self, df, y):
        X = hstack([self.words.fit_transform(df.text), 0.5 * self.labels.fit_transform(self._labels(df))]).tocsr()
        self.model = LogisticRegression(C=2, max_iter=300).fit(X, y)
        return self

    def predict(self, df):
        """(level, confidence)."""
        p = self.model.predict_proba(hstack([self.words.transform(df.text), 0.5 * self.labels.transform(self._labels(df))]).tocsr())
        return p.argmax(1), p.max(1)


def score(name, level, confidence, truth):
    ok, sure = level == truth, confidence >= MIN_CONFIDENCE
    print(f'{name}: right {ok.mean():.1%} of {len(ok)} (always the commonest: {pd.Series(truth).value_counts(normalize=True).iloc[0]:.1%}); '
          f'two levels off {np.mean(abs(level - truth) == 2):.1%}; kept (confidence >= {MIN_CONFIDENCE}) {sure.mean():.0%}, right {ok[sure].mean():.1%}; '
          + ', '.join(f'>= {t}: {ok[confidence >= t].mean():.0%} of {np.mean(confidence >= t):.0%}' for t in (0.7, 0.8))
          + f'; of those kept as family, really adult: {np.mean(truth[sure & (level == 0)] == 2):.1%}')


def main():
    data = ROOT / 'data'
    df = table(pd.read_parquet(data / 'titles_expanded.parquet'), pd.read_parquet(data / 'wiki_pages_expanded.parquet'),
               pd.read_parquet(data / 'article_facts.parquet'), pd.read_parquet(data / 'title_extras.parquet'),
               pd.read_parquet(data / 'hf' / 'titles.parquet'))
    known, usable = df[df.platform.notna()], (df.text != '') | (df.genres.map(len) > 0)
    for seed in range(3):
        test = np.random.default_rng(seed).random(len(known)) < 0.25
        score(f'streaming titles kept aside, split {seed}', *Model().fit(known[~test], known.platform[~test]).predict(known[test]),
              known.platform[test].to_numpy())
    model = Model().fit(known, known.platform)
    outside = df[df.platform.isna() & df.us.notna() & usable]
    score('films outside the streaming list, by US rating', *model.predict(outside), outside.us.to_numpy())
    train = df[df.platform.notna() | df.us.notna()]
    level, confidence = Model().fit(train, train.platform.fillna(train.us)).predict(df)
    rule = df.genres.map(genre_rule)
    keep = usable & (confidence >= MIN_CONFIDENCE) & rule.isna()
    adult = rule == 'adult'
    real = df.platform.fillna(df.us)
    source = np.select([df.platform.notna(), df.us.notna(), adult, keep], ['platform rating', 'US rating', 'genre', 'predicted'], None)
    final = real.fillna(pd.Series(2.0, df.index).where(adult)).fillna(pd.Series(level, df.index).where(keep))
    out = pd.DataFrame({'wikidata_id': df.wikidata_id, 'maturity': final.map(lambda v: LEVELS[int(v)] if pd.notna(v) else None),
                        'maturity_source': source, 'maturity_confidence': pd.Series(confidence, df.index).round(2).where(source == 'predicted')})
    out.to_parquet(data / 'title_maturity.parquet', index=False)
    print(out.maturity_source.value_counts(dropna=False).to_dict(), out.maturity.value_counts(dropna=False).to_dict())


if __name__ == '__main__':
    main()

"""Reviews of a title, shown on the Search tab."""
from mini_imdb.ui.common import MISSING, catalog, ratings


OFFLINE = "_Wikipedia can't be reached right now, so critics' reviews are missing. Pick the title again in a minute._"
NO_MODEL = MISSING.format(what='The sentiment model', cmd='python -m scripts.train_sentiment')


def wiki(i) -> dict:
    from mini_imdb.data import wikipage
    r = catalog().loc[i]
    return wikipage.lookup(i, r.title, int(r.year), r.type)


def title_reviews(i) -> tuple[list[str], str]:
    """Critics' reception from Wikipedia, then offline IMDb user reviews; and a note with critics' scores and sources."""
    if not i:
        return [], ''
    from mini_imdb.reviews.store import reviews_for
    w = wiki(i)
    critics = w.get('reception', [])
    imdb_id = ratings()['imdb_id'].get(i) if 'imdb_id' in ratings() else None
    users = reviews_for(imdb_id) if isinstance(imdb_id, str) else []
    offline = OFFLINE + '\n\n' if w.get('offline') else ''
    sources = ([f"critics' reception from [Wikipedia]({w['url']}) (CC BY-SA 4.0)"] if critics or w.get('scores') else []) + \
              (['IMDb user reviews from the Stanford Large Movie Review Dataset'] if users else [])
    scores = ''.join(f'\n- {x}' for x in w.get('scores', [])[:3])
    note = offline + (f"**Critics' scores**{scores}\n\n" if scores else '') + \
           (f"<small>Sources: {'; '.join(sources)}</small>" if sources else '')
    return critics + users, note


def review_columns(i):
    """Most convincing positive and critical reviews, side by side."""
    revs, source = title_reviews(i)
    if not revs:
        if OFFLINE in source:
            return source, ''
        none = '_No reviews found for this title on Wikipedia or in the offline set._'
        return none + '\n\n' + source, ''
    from mini_imdb.reviews.sentiment import split_reviews
    try:
        pos, neg = split_reviews(revs, n=3)
    except FileNotFoundError:
        return NO_MODEL + '\n\n' + source, ''

    def fmt(items, icon):
        if not items:
            return f'_No {icon} reviews._'
        return '\n\n'.join(
            f"**{d['prob']:.0%} sure**{' · ' + ', '.join(d['aspects']) if d.get('aspects') else ''}  \n"
            f"<small>{d['text'][:600]}{'…' if len(d['text']) > 600 else ''}</small>" for d in items)
    return ('#### 👍 Top positive reviews\n\n' + fmt(pos, 'positive') + '\n\n' + source,
            '#### 👎 Top critical reviews\n\n' + fmt(neg, 'critical'))

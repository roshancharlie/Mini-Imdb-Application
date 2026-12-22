"""Reviews of a title (also shown on the Search tab) and the Review analyzer tab."""
import gradio as gr

from mini_imdb.ui.common import MISSING, catalog, ratings, suggest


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
    sources = ([f"critics' reception from [Wikipedia]({w['url']}) (CC BY-SA 4.0)"] if critics else []) + \
              (['IMDb user reviews from the Stanford Large Movie Review Dataset'] if users else [])
    scores = ''.join(f'\n- {x}' for x in w.get('scores', [])[:3])
    note = (f"**Critics' scores**{scores}\n\n" if scores else '') + \
           (f"<small>Sources: {'; '.join(sources)}</small>" if sources else '')
    return critics + users, note


def review_columns(i):
    """Most convincing positive and critical reviews, side by side."""
    revs, source = title_reviews(i)
    if not revs:
        none = '_No reviews found for this title on Wikipedia or in the offline set._'
        return none, ''
    from mini_imdb.reviews.sentiment import split_reviews
    try:
        pos, neg = split_reviews(revs, n=3)
    except FileNotFoundError:
        return NO_MODEL, ''

    def fmt(items, icon):
        if not items:
            return f'_No {icon} reviews._'
        return '\n\n'.join(
            f"**{d['prob']:.0%} sure**{' · ' + ', '.join(d['aspects']) if d.get('aspects') else ''}  \n"
            f"<small>{d['text'][:600]}{'…' if len(d['text']) > 600 else ''}</small>" for d in items)
    return fmt(pos, 'positive') + '\n\n' + source, fmt(neg, 'critical')


def analyze_reviews(text, title_id):
    """Pasted reviews if any, else the picked title's reviews: Wikipedia's critics, then offline IMDb user reviews."""
    from mini_imdb.reviews.sentiment import aspects, predict
    reviews = [t for t in text.split('\n\n') if t.strip()] if text and text.strip() else []
    head = ''
    if not reviews and title_id:
        r = catalog().loc[title_id]
        reviews, note = title_reviews(title_id)
        head = f"## {r.title} ({r.year}) · {r.type}\n\n{note}\n\n"
        if not reviews:
            return head + '_No reviews found for this title on Wikipedia or in the offline set._'
    if not reviews:
        return '_Pick a movie or series, or paste reviews (separate several with a blank line)._'
    try:
        preds = predict(reviews)
    except FileNotFoundError:
        return NO_MODEL
    out = []
    for rev, (lab, p) in zip(reviews, preds):
        asp = ' · '.join(f"{a}: {'👍' if l == 'Positive' else '👎'}" for a, (l, _) in aspects(rev).items())
        out.append(f"**{'🟢' if lab == 'Positive' else '🔴'} {lab}** ({p:.0%}) {('— ' + asp) if asp else ''}  \n"
                   f"<small>{rev[:400]}{'…' if len(rev) > 400 else ''}</small>")
    pos = sum(lab == 'Positive' for lab, _ in preds)
    return head + f"### {pos}/{len(reviews)} positive\n\n" + '\n\n'.join(out)


def build_tab():
    r_title = gr.Dropdown(label='Movie or series', choices=[], filterable=True, info='Start typing; typos are fine')
    r_text = gr.Textbox(lines=4, label='Or paste your own reviews (separate several with a blank line)')
    r_btn = gr.Button('Analyse pasted reviews', variant='primary')
    r_out = gr.Markdown()
    r_title.key_up(suggest, None, r_title, trigger_mode='always_last', show_progress='hidden')
    r_title.change(lambda i: analyze_reviews('', i), r_title, r_out)
    r_btn.click(analyze_reviews, [r_text, r_title], r_out)

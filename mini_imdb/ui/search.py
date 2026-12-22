"""Search tab: a title's details, similar titles, reviews and cast."""
from functools import lru_cache

import gradio as gr
import pandas as pd

from mini_imdb.recommend.similar import DIVERSITY
from mini_imdb.ui.common import (MISSING, PLATFORMS, TYPES, card_list, catalog, rating_text, recommender, suggest,
                                 types_arg)
from mini_imdb.ui.people import credits_choices, filmography_view
from mini_imdb.ui.reviews import review_columns, wiki


PAGE, PAGES = 10, 10  # "You may also like" shows up to 100 titles, 10 per page


def show_title(i, diversity, type_filter, platforms):
    if not i:
        return ''
    r = catalog().loc[i]
    details = (f"## {r.title} ({r.year})\n{r.type} · {', '.join(r.genres)} · {r.age_rating} "
               f"{'· %d min' % r.duration_min if pd.notna(r.duration_min) else ''} {rating_text(i)}\n\n"
               f"**Where to watch:** {', '.join(r.platforms)}\n\n{r.description}\n\n"
               f"**Director:** {', '.join(r.directors) or '—'}  \n**Cast:** {', '.join(r.cast[:8]) or '—'}")
    return details


@lru_cache(maxsize=32)
def _ranking(i, diversity, types, platforms):
    rec = recommender()
    kw = dict(types=list(types) or None, platforms=list(platforms) or None, diversity=diversity, quality_w=0.2)
    first = rec.similar(i, k=PAGE, **kw)  # page 1 stays the evaluated top 10; a longer list re-ranks a bigger pool
    seen = {r[0] for r in first}
    return first + [r for r in rec.similar(i, k=PAGE * PAGES, **kw) if r[0] not in seen]


def recs_page(i, diversity, type_filter, platforms, page=1):
    """One page of "You may also like", the page number kept in range, and its label."""
    if not i:
        return '', 1, ''
    try:
        ranked = _ranking(i, diversity, tuple(types_arg(type_filter) or ()), tuple(sorted(platforms or ())))
    except (ImportError, FileNotFoundError):
        return MISSING.format(what='The recommender index', cmd='python scripts/build_index.py'), 1, ''
    pages = max(1, -(-len(ranked) // PAGE))
    page = min(max(int(page), 1), pages)
    start = (page - 1) * PAGE
    return card_list(ranked[start:start + PAGE], start + 1), page, f'Page {page} of {pages}'


def poster(i):
    """A free-licence image from the title's Wikipedia article; most film posters there are non-free, so often none."""
    url = wiki(i).get('image') if i else None
    return gr.Image(value=url, visible=bool(url))


def build_tab():
    with gr.Row():
        query = gr.Dropdown(label='Title', choices=[], filterable=True, scale=3, info='Start typing; typos are fine')
        type_f = gr.Radio(TYPES, value='All', label='Type', scale=1)
    with gr.Row():
        plat_f = gr.CheckboxGroup(PLATFORMS, label='Only on (optional)')
        diversity = gr.Slider(0, 0.5, value=DIVERSITY, step=0.05, label='More variety in "You may also like"')
    with gr.Row():
        poster_img = gr.Image(label='Poster', height=360, scale=1, show_label=False, visible=False)
        details = gr.Markdown(scale=3)
    gr.Markdown('### You may also like')
    recs = gr.Markdown()
    page = gr.State(1)
    with gr.Row():
        prev_btn = gr.Button('← Previous', size='sm', scale=0)
        page_label = gr.Markdown()
        next_btn = gr.Button('Next →', size='sm', scale=0)
    gr.Markdown('### What reviewers say')
    with gr.Row():
        with gr.Column():
            gr.Markdown('#### 👍 Top positive reviews')
            pos_reviews = gr.Markdown()
        with gr.Column():
            gr.Markdown('#### 👎 Top critical reviews')
            neg_reviews = gr.Markdown()
    gr.Markdown('### Cast and crew filmography')
    credit = gr.Dropdown(label='Director or actor in this title', choices=[])
    filmography_view(credit)
    query.change(credits_choices, query, credit)
    # always_last: only the newest keystroke is answered, so stale replies can't pile up and undo a pick
    query.key_up(suggest, [type_f], query, trigger_mode='always_last', show_progress='hidden')
    filters = [query, diversity, type_f, plat_f]
    for ev in (query.change, diversity.release, type_f.change, plat_f.change):
        ev(show_title, filters, details)
        ev(recs_page, filters, [recs, page, page_label])  # a new title or filter starts again at page 1
    prev_btn.click(lambda *a: recs_page(*a[:4], a[4] - 1), filters + [page], [recs, page, page_label])
    next_btn.click(lambda *a: recs_page(*a[:4], a[4] + 1), filters + [page], [recs, page, page_label])
    query.change(poster, query, poster_img)
    query.change(review_columns, query, [pos_reviews, neg_reviews])

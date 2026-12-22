"""Search tab: a title's details, similar titles, reviews and cast."""
import gradio as gr
import pandas as pd

from mini_imdb.recommend.similar import DIVERSITY
from mini_imdb.ui.common import (MISSING, PLATFORMS, TYPES, card_list, catalog, rating_text, recommender, suggest,
                                 types_arg)
from mini_imdb.ui.people import credits_choices, filmography_view
from mini_imdb.ui.reviews import review_columns, wiki


def show_title(i, diversity, type_filter, platforms):
    if not i:
        return '', ''
    r = catalog().loc[i]
    details = (f"## {r.title} ({r.year})\n{r.type} · {', '.join(r.genres)} · {r.age_rating} "
               f"{'· %d min' % r.duration_min if pd.notna(r.duration_min) else ''} {rating_text(i)}\n\n"
               f"**Where to watch:** {', '.join(r.platforms)}\n\n{r.description}\n\n"
               f"**Director:** {', '.join(r.directors) or '—'}  \n**Cast:** {', '.join(r.cast[:8]) or '—'}")
    try:
        recs = recommender().similar(i, k=10, types=types_arg(type_filter), platforms=platforms or None,
                                     diversity=diversity, quality_w=0.2)
        recs_md = card_list(recs)
    except (ImportError, FileNotFoundError):
        recs_md = MISSING.format(what='The recommender index', cmd='python scripts/build_index.py')
    return details, recs_md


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
    for ev in (query.change, diversity.release, type_f.change, plat_f.change):
        ev(show_title, [query, diversity, type_f, plat_f], [details, recs])
    query.change(poster, query, poster_img)
    query.change(review_columns, query, [pos_reviews, neg_reviews])

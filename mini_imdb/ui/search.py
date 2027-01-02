"""Search tab: a title's details, similar titles, reviews and cast."""
import re
from functools import lru_cache

import gradio as gr
import pandas as pd

from mini_imdb.config import PAGE, PAGES, SIMILAR_DIVERSITY as DIVERSITY
from mini_imdb.search import missing
from mini_imdb.ui.common import (INDEX_ERRORS, NO_INDEX, PLATFORMS, TYPES, card_list, catalog, rating_text, recommender,
                                 search_index, starters, suggest, types_arg)
from mini_imdb.ui.people import credits_choices, filmography_view
from mini_imdb.ui.reviews import review_columns, wiki



def show_title(i):
    if not i:
        return ''
    r = catalog().loc[i]
    details = (f"## {r.title} ({r.year})\n**Where to watch (late 2021):** {', '.join(r.platforms)}\n\n"
               f"{r.type} · {', '.join(r.genres)} · {' / '.join(r.age_ratings)} "
               f"{'· %d min' % r.duration_min if pd.notna(r.duration_min) else ''} {rating_text(i)}\n\n"
               f"{r.description}\n\n"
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
    except INDEX_ERRORS:
        return NO_INDEX, 1, ''
    pages = max(1, -(-len(ranked) // PAGE))
    page = min(max(int(page), 1), pages)
    start = (page - 1) * PAGE
    return card_list(ranked[start:start + PAGE], start + 1), page, f'Page {page} of {pages}'


def poster(i):
    """A free-licence image from the title's Wikipedia article; most film posters there are non-free, so often none."""
    url = wiki(i).get('image') if i else None
    return gr.Image(value=url, visible=bool(url))


def missing_notice(text, type_filter='All', platforms=None):
    """(notice under the search box, "Search by description instead" button, the text the notice is about)."""
    found = missing.spot(text, search_index())
    if found is None:
        return clear_notice()
    kind, row = found
    ask = kind == 'unknown' and missing.can_describe()
    if kind == 'unknown':
        md = (f'**No title called "{_plain(text)}" was found.** Check the spelling'
              f"{', or describe what it is about' if ask else ''}.")
    elif kind == 'elsewhere':
        title, year = row
        md = f"**{_plain(title)}{f' ({year})' if year else ''} isn't in this app's lists.**"
    else:
        t = missing.describe._index()[0].loc[row]
        year = f' ({t.year})' if pd.notna(t.year) else ''
        picks = missing.replacements(row, types_arg(type_filter), platforms)
        md = f"**{_plain(t.title)}{year} isn't in this app's lists.** Titles like it that are:\n\n{card_list(picks)}"
    return md, gr.Button(visible=ask), text


def _plain(text):
    return re.sub(r'([\\`*_\[\]<>#|~])', r'\\\1', ' '.join(text.split()))


def notice_typed(data: gr.KeyUpData, type_filter='All', platforms=None):
    return missing_notice(data.input_value, type_filter, platforms)


def clear_notice():
    return '', gr.Button(visible=False), ''


def described_notice(text, type_filter='All', platforms=None):
    """The button's answer: catalogue titles that match the typed text as a description."""
    rows = missing.by_description(text, types_arg(type_filter), platforms)
    return f'**Titles that match "{_plain(text)}":**\n\n{card_list(rows)}'


def build_tab(demo):
    gr.Markdown(f'Look up a title to see where to watch it, what it is about, similar titles, reviews and cast. Covers the '
                f'{len(catalog()):,} that were on Netflix, Prime Video or Disney+ in late 2021.')
    query = gr.Dropdown(label='Title', choices=[], filterable=True, info='Start typing; typos are fine')
    with gr.Accordion('Filters: type, and where the similar titles are', open=False), gr.Row():
        type_f = gr.Radio(TYPES, value='All', label='Type')
        plat_f = gr.CheckboxGroup(PLATFORMS, label='Similar titles only on')
        diversity = gr.Slider(0, 0.5, value=DIVERSITY, step=0.05, label='More variety in "You may also like"')
    notice = gr.Markdown(elem_classes='cards')
    ask = gr.Button('Search by description instead', visible=False, size='sm')
    typed = gr.State('')  # the box empties on blur, so the button and the filters read what was typed from here
    with gr.Column(visible=False) as result:  # nothing to show until a title is picked
        with gr.Row():
            poster_img = gr.Image(label='Poster', height=360, scale=1, show_label=False, visible=False)
            details = gr.Markdown(scale=3)
        gr.Markdown('### You may also like')
        recs = gr.Markdown(elem_classes='cards')
        page = gr.State(1)
        with gr.Row():
            prev_btn = gr.Button('← Previous', size='sm', scale=0, min_width=100)
            page_label = gr.Markdown()
            next_btn = gr.Button('Next →', size='sm', scale=0, min_width=100)
        gr.Markdown('### What reviewers say')
        with gr.Row():
            with gr.Column():  # columns, as they stack in a narrow window
                pos_reviews = gr.Markdown()
            with gr.Column():
                neg_reviews = gr.Markdown()
        gr.Markdown('### Cast and crew filmography')
        credit = gr.Dropdown(label='Director or actor in this title', choices=[])
        filmography_view(credit)
    gr.on([demo.load, type_f.change], lambda t, q: gr.Dropdown() if q else gr.Dropdown(choices=starters(t)),
          [type_f, query], query, show_progress='hidden')
    query.change(lambda i: gr.Column(visible=bool(i)), query, result, show_progress='hidden')
    query.change(show_title, query, details)
    query.change(credits_choices, query, credit)
    # always_last: only the newest keystroke is answered, so stale replies can't pile up and undo a pick
    query.key_up(suggest, [type_f], query, trigger_mode='always_last', show_progress='hidden')
    # its own listener: the suggestions never wait for the notice, which only ever adds to them
    noticed = query.key_up(notice_typed, [type_f, plat_f], [notice, ask, typed], trigger_mode='always_last',
                           show_progress='hidden')
    gr.on([query.change, query.select], clear_notice, None, [notice, ask, typed], cancels=[noticed])
    gr.on([type_f.change, plat_f.change], missing_notice, [typed, type_f, plat_f], [notice, ask, typed])
    ask.click(described_notice, [typed, type_f, plat_f], notice)
    filters = [query, diversity, type_f, plat_f]
    for ev in (query.change, diversity.release, type_f.change, plat_f.change):
        ev(recs_page, filters, [recs, page, page_label])  # a new title or filter starts again at page 1
    prev_btn.click(lambda *a: recs_page(*a[:4], a[4] - 1), filters + [page], [recs, page, page_label])
    next_btn.click(lambda *a: recs_page(*a[:4], a[4] + 1), filters + [page], [recs, page, page_label])
    # one after the other: both read the title's Wikipedia article, and the second finds it cached
    query.change(poster, query, poster_img).then(review_columns, query, [pos_reviews, neg_reviews])

"""Mini IMDb: search, 'you may also like', critically acclaimed, best watches, weekend playlist, review analysis, cast and crew filmographies."""
import gradio as gr
import pandas as pd

from mini_imdb.data.catalog import load_catalog
from mini_imdb.ui import people, search
from mini_imdb.ui.common import MISSING, PLATFORMS, TYPES, card_list, catalog, suggest, types_arg
# the names below that app.py does not use itself are re-exported for tests/test_app.py
from mini_imdb.ui.people import (FILM_COLUMNS, NO_PEOPLE, PEOPLE_NAMES, PICK_PERSON, credits_choices, film_view,
                                 load_films, suggest_people)
from mini_imdb.ui.reviews import NO_MODEL, title_reviews

MOODS = ['any', 'light', 'tense', 'dark', 'uplifting']


def acclaimed_table(type_filter, genre, decade, platform, hidden):
    try:
        from mini_imdb.recommend.quality import acclaimed
        df = acclaimed(k=25, type=None if type_filter == 'All' else type_filter, genre=genre or None,
                       decade=int(decade[:4]) if decade and decade != 'All' else None,
                       platform=None if platform == 'All' else platform, hidden_gems=hidden)
    except (ImportError, FileNotFoundError):
        return pd.DataFrame({'note': [MISSING.format(what='Ratings', cmd='python scripts/download_data.py imdb')]})
    df.insert(3, 'type', df['id'].map(catalog()['type']))
    df['platforms'] = df['platforms'].map(', '.join)
    return df.drop(columns=['id']).round({'score': 3})


def best_watches_md(hidden, type_filter, platforms, *picks):
    seeds = [p for p in dict.fromkeys(picks) if p]
    if not seeds:
        return '_Pick one to three titles you liked._'
    from mini_imdb.recommend.playlist import best_watches
    return card_list(best_watches(seeds, k=10, hidden_gems=hidden, types=types_arg(type_filter),
                                  platforms=platforms or None))


def playlist_md(hours, mood, platforms, *picks):
    seeds = [p for p in dict.fromkeys(picks) if p]
    if not seeds:
        return '_Pick one to three films you liked._'
    from mini_imdb.recommend.playlist import weekend_playlist
    plan = weekend_playlist(seeds, hours=hours, platforms=platforms or None, mood=None if mood == 'any' else mood)
    if not plan:
        return '_Nothing fits that time budget with these filters._'
    total = sum(p['minutes'] for p in plan)
    lines = [f"### Your weekend: {len(plan)} films, {total // 60} h {total % 60} min"]
    lines += [f"**{p['slot'].title()}: {p['title']}** · {p['minutes']} min · "
              f"{', '.join(catalog().loc[p['id']].platforms)}  \n<small>{p['why']}</small>" for p in plan]
    return '\n\n'.join(lines)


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


def seed_picker(lbl):
    """Three single-choice boxes: a multiselect filters choices in the browser by the typed text,
    which hides the typo-tolerant matches the server sends."""
    gr.Markdown(f'**{lbl}**')
    with gr.Row():
        picks = [gr.Dropdown(label=f'Title {n}', choices=[], filterable=True, info='Start typing; typos are fine')
                 for n in (1, 2, 3)]
    for box in picks:
        box.key_up(suggest, None, box, trigger_mode='always_last', show_progress='hidden')
    return picks


with gr.Blocks(title='Mini IMDb') as demo:
    gr.Markdown(f'# 🎬 Mini IMDb\nSearch {len(catalog()):,} movies and shows on Netflix, Prime Video and Disney+.')
    with gr.Tab('Search'):
        search.build_tab()

    with gr.Tab('People'):
        people.build_tab()

    with gr.Tab('Critically acclaimed'):
        with gr.Row():
            a_type = gr.Radio(TYPES, value='Movie', label='Type')
            a_genre = gr.Dropdown(sorted({g for gs in load_catalog().genres for g in gs}), label='Genre')
            a_decade = gr.Dropdown(['All'] + [f'{d}s' for d in range(2020, 1910, -10)], value='All', label='Decade')
            a_plat = gr.Dropdown(['All'] + PLATFORMS, value='All', label='Platform')
            a_hidden = gr.Checkbox(label='Hidden gems (great but little-known)')
        a_out = gr.Dataframe(wrap=True)
        a_inputs = [a_type, a_genre, a_decade, a_plat, a_hidden]
        for c in a_inputs:
            c.change(acclaimed_table, a_inputs, a_out)
        demo.load(acclaimed_table, a_inputs, a_out)

    with gr.Tab('Best watches for you'):
        b_seeds = seed_picker('Titles you liked (1–3)')
        with gr.Row():
            b_type = gr.Radio(TYPES, value='All', label='Type')
            b_plat = gr.CheckboxGroup(PLATFORMS, label='Services you have')
            b_hidden = gr.Checkbox(label='Hidden gems')
        b_out = gr.Markdown()
        for c in (*b_seeds, b_type, b_plat, b_hidden):
            c.change(best_watches_md, [b_hidden, b_type, b_plat, *b_seeds], b_out)

    with gr.Tab('Weekend playlist'):
        p_seeds = seed_picker('Films you liked (1–3)')
        with gr.Row():
            p_hours = gr.Slider(2, 12, value=6, step=0.5, label='Hours you have')
            p_mood = gr.Radio(MOODS, value='any', label='Mood')
            p_plat = gr.CheckboxGroup(PLATFORMS, label='Services you have')
        p_btn = gr.Button('Plan my weekend', variant='primary')
        p_out = gr.Markdown()
        p_btn.click(playlist_md, [p_hours, p_mood, p_plat, *p_seeds], p_out)

    with gr.Tab('Review analyzer'):
        r_title = gr.Dropdown(label='Movie or series', choices=[], filterable=True, info='Start typing; typos are fine')
        r_text = gr.Textbox(lines=4, label='Or paste your own reviews (separate several with a blank line)')
        r_btn = gr.Button('Analyse pasted reviews', variant='primary')
        r_out = gr.Markdown()
        r_title.key_up(suggest, None, r_title, trigger_mode='always_last', show_progress='hidden')
        r_title.change(lambda i: analyze_reviews('', i), r_title, r_out)
        r_btn.click(analyze_reviews, [r_text, r_title], r_out)

if __name__ == '__main__':
    demo.launch()

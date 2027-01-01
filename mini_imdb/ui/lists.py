"""The list tabs: critically acclaimed, best watches for you and weekend playlist."""
import gradio as gr
import pandas as pd

from mini_imdb.data.catalog import load_catalog
from mini_imdb.ui.common import (INDEX_ERRORS, MISSING, NO_INDEX, PLATFORMS, TYPES, card_list, catalog, recommender,
                                 suggest, types_arg)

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


def best_watches_md(stored, hidden, type_filter, platforms, *picks):
    """The picks and the 'already seen' box. picks: three boxes for you, then three for a friend."""
    # stored comes from the person's browser: keep only ids the catalogue has
    seen = [i for i in stored if isinstance(i, str) and i in catalog().index] if isinstance(stored, list) else []
    seen = list(dict.fromkeys(seen))
    seeds, friend = ([p for p in dict.fromkeys(boxes) if p] for boxes in (picks[:3], picks[3:]))
    shown = []
    if not seeds and not friend:
        md = '_Pick one to three titles you liked._'
    else:
        from mini_imdb.recommend.playlist import best_watches
        try:
            shown = best_watches(seeds, k=10, hidden_gems=hidden, types=types_arg(type_filter),
                                 platforms=platforms or None, friend_ids=friend, seen_ids=seen, rec=recommender())
            md = card_list(shown)
        except INDEX_ERRORS:
            md = NO_INDEX
    # seen titles stay listed, ticked, for undo; first, so a tick barely shifts the boxes after it
    choices = [(f'{catalog().title[i]} ({catalog().year[i]})', i) for i in [*seen, *(p[0] for p in shown)]]
    return md, gr.CheckboxGroup(choices=choices, value=seen, visible=bool(choices))


def playlist_md(hours, mood, platforms, *picks):
    seeds = [p for p in dict.fromkeys(picks) if p]
    if not seeds:
        return '_Pick one to three films you liked._'
    from mini_imdb.recommend.playlist import weekend_playlist
    try:
        plan = weekend_playlist(seeds, hours=hours, platforms=platforms or None, mood=None if mood == 'any' else mood,
                                rec=recommender())
    except INDEX_ERRORS:
        return NO_INDEX
    if not plan:
        return '_Nothing fits that time budget with these filters._'
    total = sum(p['minutes'] for p in plan)
    lines = [f"### Your weekend: {len(plan)} films, {total // 60} h {total % 60} min"]
    lines += [f"**{p['slot'].title()}: {p['title']}** · {p['minutes']} min · "
              f"{', '.join(catalog().loc[p['id']].platforms)}  \n<small>{p['why']}</small>" for p in plan]
    return '\n\n'.join(lines)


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


def acclaimed_tab(demo):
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


def best_watches_tab():
    b_seeds = seed_picker('Titles you liked (1–3)')
    with gr.Accordion('Movie night: add what a friend liked', open=False):
        b_seeds += seed_picker('Titles your friend liked (1–3)')
    with gr.Row():
        b_type = gr.Radio(TYPES, value='All', label='Type')
        b_plat = gr.CheckboxGroup(PLATFORMS, label='Services you have')
        b_hidden = gr.Checkbox(label='Hidden gems')
    b_out = gr.Markdown()
    b_box = gr.CheckboxGroup(label='Already seen? Tick to swap it out, untick to bring it back', visible=False)
    # fixed key and secret: the random defaults would lose the list when the app restarts
    b_seen = gr.BrowserState([], storage_key='mini_imdb_seen', secret='mini_imdb_seen')
    # wrapped, or Gradio spreads the ticked list over the outputs
    b_box.input(None, b_box, b_seen, js='ids => [ids]')
    for c in (*b_seeds, b_type, b_plat, b_hidden, b_seen):
        c.change(best_watches_md, [b_seen, b_hidden, b_type, b_plat, *b_seeds], [b_out, b_box])


def playlist_tab():
    p_seeds = seed_picker('Films you liked (1–3)')
    with gr.Row():
        p_hours = gr.Slider(2, 12, value=6, step=0.5, label='Hours you have')
        p_mood = gr.Radio(MOODS, value='any', label='Mood')
        p_plat = gr.CheckboxGroup(PLATFORMS, label='Services you have')
    p_btn = gr.Button('Plan my weekend', variant='primary')
    p_out = gr.Markdown()
    p_btn.click(playlist_md, [p_hours, p_mood, p_plat, *p_seeds], p_out)

"""The list tabs: critically acclaimed, best watches for you and weekend playlist."""
import gradio as gr
import pandas as pd

from mini_imdb.data.catalog import load_catalog
from mini_imdb.ui.common import (INDEX_ERRORS, MISSING, NO_INDEX, PLATFORMS, TYPES, card_list, catalog, recommender,
                                 starters, suggest_liked, types_arg, where_to_watch)

MOODS = ['any', 'light', 'tense', 'dark', 'uplifting']
RATINGS_CMD = 'python scripts/download_data.py imdb` and then `python -m mini_imdb.data.ratings'
NO_RATINGS = f'Ratings are not built, so ranking ignores acclaim. To add them, run `{RATINGS_CMD}`.'


def age_picker():
    return gr.Radio([('Any', ''), ('Teens', 'teens'), ('Kids', 'kids')], value='', label='Age limit',
                    info='Goes by the age rating and leaves unrated titles out. Kids also leaves out horror and '
                         'thrillers. No promise that a title suits children.')


def english_box():
    return gr.Checkbox(label='English only', info='Goes by the original language and leaves out titles where it is unknown.')


def ratings_note(hidden=False):
    from mini_imdb.recommend.similar import _quality
    if _quality() is not None:
        return ''
    return f"_{NO_RATINGS}{' Hidden gems has no effect until then.' if hidden else ''}_\n\n"


def starting_note(picked, hidden=False):
    return ratings_note(hidden) + ('' if picked else '_Well-known titles to start with. Pick one to three '
                                                     'you liked above and the list follows your taste._\n\n')


def acclaimed_table(type_filter, genre, decade, platform, hidden):
    try:
        from mini_imdb.recommend.quality import acclaimed
        df = acclaimed(k=25, type=None if type_filter == 'All' else type_filter, genre=genre or None,
                       decade=int(decade[:4]) if decade and decade != 'All' else None,
                       platform=None if platform == 'All' else platform, hidden_gems=hidden)
    except (ImportError, FileNotFoundError):
        return pd.DataFrame({'note': [MISSING.format(what='Ratings', cmd=RATINGS_CMD)]})
    return pd.DataFrame({'Title': df['title'], 'Where to watch': df['platforms'].map(', '.join),
                         'IMDb rating': df['imdb_rating'].map('{:.1f}'.format), 'Votes': df['num_votes'].map('{:,}'.format),
                         'Year': df['year'], 'Type': df['id'].map(catalog()['type'])})


def stored_ids(stored):
    """What the person's browser kept, without repeats and ids the catalogue lacks."""
    stored = stored if isinstance(stored, list) else []
    return list(dict.fromkeys(i for i in stored if isinstance(i, str) and i in catalog().index))


def best_watches_md(seen, liked, hidden, type_filter, platforms, age, english, *picks):
    """The picks, the 'liked it' box and the 'already seen' box. picks: three boxes for you, then three for a friend."""
    seen, liked = stored_ids(seen), stored_ids(liked)
    seeds, friend = ([p for p in dict.fromkeys(boxes) if p] for boxes in ((*picks[:3], *liked), picks[3:]))
    shown = []
    from mini_imdb.recommend.playlist import best_watches
    try:
        shown = best_watches(seeds, k=10, hidden_gems=hidden, types=types_arg(type_filter), platforms=platforms or None,
                             friend_ids=friend, seen_ids=seen, age=age, english=english,
                             rec=recommender())
        md = starting_note(seeds or friend, hidden) + card_list(shown)
    except INDEX_ERRORS:
        md = NO_INDEX
    return md, tick_box(liked, shown), tick_box(seen, shown)


def tick_box(ticked, shown):
    # ticked titles stay listed for undo; first, so a tick barely shifts the boxes after it
    ids = dict.fromkeys([*ticked, *(p[0] for p in shown)])
    return gr.CheckboxGroup(choices=[(f'{catalog().title[i]} ({catalog().year[i]})', i) for i in ids], value=ticked,
                            visible=bool(ids))


def playlist_md(hours, mood, platforms, age, english, *picks):
    seeds = [p for p in dict.fromkeys(picks) if p]
    from mini_imdb.recommend.playlist import weekend_playlist
    try:
        plan = weekend_playlist(seeds, hours=hours, platforms=platforms or None, mood=None if mood == 'any' else mood,
                                age=age, english=english, rec=recommender())
    except INDEX_ERRORS:
        return NO_INDEX
    if not plan:
        return starting_note(seeds) + '_Nothing fits that time budget with these filters. Try more hours or fewer filters._'
    total = sum(p['minutes'] for p in plan)
    lines = [f"### Your weekend: {len(plan)} films, {total // 60} h {total % 60} min"]
    lines += [f"**{p['slot'].title()}: {p['title']}** · {p['minutes']} min  \n"
              f"{where_to_watch(p['id'])}  \n<small>{p['why']}</small>" for p in plan]
    return starting_note(seeds) + '\n\n'.join(lines)


def starter_boxes():
    return [gr.Dropdown(choices=starters())] * 3


def seed_picker(lbl, demo):
    """Three single-choice boxes: a multiselect filters choices in the browser by the typed text,
    which hides the typo-tolerant matches the server sends."""
    gr.Markdown(f'**{lbl}**')
    with gr.Row():
        picks = [gr.Dropdown(label=f'Title {n}', choices=[], filterable=True, info='Start typing; typos are fine')
                 for n in (1, 2, 3)]
    for box in picks:
        box.key_up(suggest_liked, None, box, trigger_mode='always_last', show_progress='hidden')
    demo.load(starter_boxes, None, [*picks], show_progress='hidden')
    return picks


def acclaimed_tab(demo):
    gr.Markdown('The best-rated titles by IMDb rating and number of votes, best first.')
    with gr.Row():
        a_type = gr.Radio(TYPES, value='Movie', label='Type')
        a_genre = gr.Dropdown([('All', ''), *sorted({g for gs in load_catalog().genres for g in gs})], value='', label='Genre')
        a_decade = gr.Dropdown(['All'] + [f'{d}s' for d in range(2020, 1910, -10)], value='All', label='Decade')
        a_plat = gr.Dropdown(['All'] + PLATFORMS, value='All', label='Platform')
        a_hidden = gr.Checkbox(label='Hidden gems (great but little-known)')
    a_out = gr.Dataframe(wrap=True)
    a_inputs = [a_type, a_genre, a_decade, a_plat, a_hidden]
    for c in a_inputs:
        c.change(acclaimed_table, a_inputs, a_out)
    demo.load(acclaimed_table, a_inputs, a_out)


def best_watches_tab(demo):
    gr.Markdown(f'Ten picks for you, from {len(catalog()):,} titles that were on Netflix, Prime Video or Disney+ in late 2021.')
    b_seeds = seed_picker('Titles you liked (1–3)', demo)
    with gr.Accordion('Movie night: add what a friend liked', open=False):
        b_seeds += seed_picker('Titles your friend liked (1–3)', demo)
    with gr.Row():
        b_type = gr.Radio(TYPES, value='All', label='Type')
        b_plat = gr.CheckboxGroup(PLATFORMS, label='Services you have')
    with gr.Accordion('More filters: hidden gems, age limit, English only', open=False), gr.Row():
        b_hidden = gr.Checkbox(label='Hidden gems')
        b_age = age_picker()
        b_english = english_box()
    b_out = gr.Markdown(elem_classes='cards')
    b_liked_box = gr.CheckboxGroup(label='Liked one of these? Tick it and the list follows, also on your next visit',
                                   visible=False)
    b_box = gr.CheckboxGroup(label='Already seen? Tick to swap it out, untick to bring it back', visible=False)
    # fixed keys and secrets: the random defaults would lose the lists when the app restarts
    b_liked, b_seen = (gr.BrowserState([], storage_key=k, secret=k) for k in ('mini_imdb_liked', 'mini_imdb_seen'))
    # wrapped, or Gradio spreads the ticked list over the outputs
    b_liked_box.input(None, b_liked_box, b_liked, js='ids => [ids]')
    b_box.input(None, b_box, b_seen, js='ids => [ids]')
    for event in (demo.load, *(c.change for c in (*b_seeds, b_type, b_plat, b_hidden, b_age, b_english, b_liked, b_seen))):
        event(best_watches_md, [b_seen, b_liked, b_hidden, b_type, b_plat, b_age, b_english, *b_seeds], [b_out, b_liked_box, b_box])


def playlist_tab(demo):
    gr.Markdown('Say how many hours you have and get films that fill them, in viewing order.')
    p_seeds = seed_picker('Films you liked (1–3)', demo)
    with gr.Row():
        p_hours = gr.Slider(2, 12, value=6, step=0.5, label='Hours you have')
        p_mood = gr.Radio(MOODS, value='any', label='Mood')
        p_plat = gr.CheckboxGroup(PLATFORMS, label='Services you have')
    with gr.Accordion('More filters: age limit, English only', open=False), gr.Row():
        p_age = age_picker()
        p_english = english_box()
    p_btn = gr.Button('Plan my weekend', variant='primary')
    p_out = gr.Markdown('_Your plan will show here. Films you liked are optional._', elem_classes='cards')
    p_btn.click(playlist_md, [p_hours, p_mood, p_plat, p_age, p_english, *p_seeds], p_out)

"""Mini IMDb: search, 'you may also like', critically acclaimed, best watches, weekend playlist, review analysis, cast and crew filmographies."""
from functools import lru_cache

import gradio as gr
import pandas as pd

from mini_imdb.data.catalog import load_catalog
from mini_imdb.recommend.similar import DIVERSITY

PLATFORMS = ['Netflix', 'Prime Video', 'Disney+']
TYPES = ['All', 'Movie', 'TV Show']
MOODS = ['any', 'light', 'tense', 'dark', 'uplifting']
MISSING = '⚠️ {what} is not built yet. Run `{cmd}` (see README).'
NO_MODEL = MISSING.format(what='The sentiment model', cmd='python -m scripts.train_sentiment')
NO_PEOPLE = '⚠️ Cast and crew data is not available in this install.'
PICK_PERSON = '_Pick a person to see their filmography._'
ROLES = ['All', 'director', 'actor']
FILM_COLUMNS = ['Year', 'Title', 'Type', 'Role', 'Industry', 'Where to watch']
PEOPLE_NAMES = {}  # qid -> name: people.filmography() does not return the person's name


@lru_cache(maxsize=1)
def catalog() -> pd.DataFrame:
    return load_catalog().set_index('id', drop=False)


@lru_cache(maxsize=1)
def search_index():
    from mini_imdb.search.autocomplete import TitleIndex
    return TitleIndex()


@lru_cache(maxsize=1)
def recommender():
    from mini_imdb.recommend.similar import Recommender
    return Recommender.load()


@lru_cache(maxsize=1)
def ratings() -> pd.DataFrame:
    try:
        from mini_imdb.data.ratings import load_ratings
        return load_ratings().set_index('id')
    except (ImportError, FileNotFoundError):
        return pd.DataFrame(columns=['imdb_rating', 'num_votes'])


def types_arg(t):
    return None if t == 'All' else [t]


def rating_text(i: str) -> str:
    if i in ratings().index:
        r = ratings().loc[i]
        return f"⭐ {r.imdb_rating:.1f} ({int(r.num_votes):,} votes)"
    return ''


def suggest(data: gr.KeyUpData, type_filter='All'):
    """Autocomplete: refresh the dropdown's choices on every keystroke."""
    hits = search_index().suggest(data.input_value, limit=10, types=types_arg(type_filter))
    return gr.Dropdown(choices=[(lab, i) for i, lab in hits])


def card_list(rows) -> str:
    """rows: (id, score, reason). Markdown list with where-to-watch and rating."""
    if not rows:
        return '_Nothing matched these filters._'
    out = []
    for n, (i, _, reason) in enumerate(rows, 1):
        r = catalog().loc[i]
        out.append(f"**{n}. {r.title}** ({r.year}) · {r.type} · {', '.join(r.platforms)} {rating_text(i)}  \n"
                   f"<small>{', '.join(r.genres)} — {reason}</small>")
    return '\n\n'.join(out)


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


def wiki(i) -> dict:
    from mini_imdb.data import wikipage
    r = catalog().loc[i]
    return wikipage.lookup(i, r.title, int(r.year), r.type)


def poster(i):
    """A free-licence image from the title's Wikipedia article; most film posters there are non-free, so often none."""
    url = wiki(i).get('image') if i else None
    return gr.Image(value=url, visible=bool(url))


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


def credits_choices(title_id):
    """The picked title's directors and cast, one entry per person."""
    if not title_id:
        return gr.Dropdown(choices=[], value=None, info=None)
    try:
        from mini_imdb.data import people
    except ImportError:
        return gr.Dropdown(choices=[], value=None, info=NO_PEOPLE)
    roles = {}
    for c in people.credits(title_id):
        PEOPLE_NAMES[c['qid']] = c['name']
        roles.setdefault(c['qid'], {})[c['role']] = None
    return gr.Dropdown(choices=[(f"{PEOPLE_NAMES[q]} · {', '.join(r)}", q) for q, r in roles.items()], value=None,
                       info=None if roles else 'No cast or crew found for this title.')


def suggest_people(data: gr.KeyUpData):
    """Autocomplete for the People tab, like suggest()."""
    name = data.input_value.strip()
    if len(name) < 2:
        return gr.skip()
    try:
        from mini_imdb.data import people
    except ImportError:
        return gr.Dropdown(choices=[], info=NO_PEOPLE)
    hits = people.search_people(name, limit=10)
    PEOPLE_NAMES.update({h['qid']: h['name'] for h in hits})
    return gr.Dropdown(choices=[(f"{h['name']} — {h['description']}" if h['description'] else h['name'], h['qid'])
                                for h in hits])


def industries_of(df):
    return df['industry'].replace('', None).fillna('Other')  # unknown arrives as '' or null


def film_view(df, name, industries=(), type_filter='All', role='All', streamable=False):
    """Summary of the whole filmography, and a table of the rows that pass the filters."""
    industry = industries_of(df)
    years = df['year'].dropna()
    span = '' if years.empty else f', {years.min()}' + (f'–{years.max()}' if years.max() > years.min() else '')
    counts = ' · '.join(f'{k} {v}' for k, v in industry.value_counts().items())
    summary = f"**{name}**: {len(df)} films and series{span} · {counts}"

    roles = df['roles'].map(lambda r: r if isinstance(r, str) else ', '.join(r))
    keep = pd.Series(True, index=df.index)
    if industries:
        keep &= industry.isin(industries)
    if type_filter != 'All':
        keep &= df['type'] == type_filter
    if role != 'All':
        keep &= roles.str.contains(role)
    if streamable:
        keep &= df['catalogue_id'].notna()
    if not keep.any():
        summary += '\n\n_Nothing matched these filters._'
    where = [', '.join(p) if pd.notna(c) and len(p) else '—' for c, p in zip(df['catalogue_id'], df['platforms'])]
    table = pd.DataFrame({'Year': df['year'].astype('string').fillna('—'), 'Title': df['title'], 'Type': df['type'],
                          'Role': roles, 'Industry': industry, 'Where to watch': where}, columns=FILM_COLUMNS)
    return summary, table[keep]


def show_films(qid, df, industries, type_filter, role, streamable):
    if df is None:
        return gr.skip(), gr.skip()
    summary, table = film_view(df, PEOPLE_NAMES.get(qid, qid), industries, type_filter, role, streamable)
    return summary, gr.Dataframe(value=table, visible=not table.empty)


def load_films(qid, type_filter, role, streamable):
    """Fetch once per person; the filters then work on the stored table."""
    def nothing(message):
        return None, gr.Row(visible=False), gr.CheckboxGroup(choices=[], value=[]), message, gr.Dataframe(visible=False)

    if not qid:
        return nothing(PICK_PERSON)
    try:
        from mini_imdb.data import people
    except ImportError:
        return nothing(NO_PEOPLE)
    df = people.filmography(qid)
    if df.empty:
        return nothing('_No filmography found on Wikidata, or it took too long: clear the box and pick the person again to retry._')
    industries = sorted(industries_of(df).unique())
    return (df, gr.Row(visible=True), gr.CheckboxGroup(choices=industries, value=[]),
            *show_films(qid, df, [], type_filter, role, streamable))


def filmography_view(person):
    """Filters, summary and table for whoever is picked in the `person` dropdown."""
    films = gr.State()
    summary = gr.Markdown(PICK_PERSON)
    with gr.Row(visible=False) as filters:
        industry = gr.CheckboxGroup([], label='Industry')
        type_filter = gr.Radio(TYPES, value='All', label='Type')
        role = gr.Radio(ROLES, value='All', label='Role')
        streamable = gr.Checkbox(label='Only titles I can stream')
    table = gr.Dataframe(wrap=True, visible=False)
    gr.Markdown('<small>Source: Wikidata (CC0).</small>')
    person.change(load_films, [person, type_filter, role, streamable], [films, filters, industry, summary, table])
    for c in (industry, type_filter, role, streamable):
        c.input(show_films, [person, films, industry, type_filter, role, streamable], [summary, table])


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

    with gr.Tab('People'):
        who = gr.Dropdown(label='Actor or director', choices=[], filterable=True, info='Type at least 2 letters')
        who.key_up(suggest_people, None, who, trigger_mode='always_last', show_progress='hidden')
        filmography_view(who)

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

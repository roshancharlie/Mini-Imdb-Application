"""People tab and the filmography view it shares with the Search tab."""
import gradio as gr
import pandas as pd

from mini_imdb.ui.common import MISSING, TYPES


NO_PEOPLE = '⚠️ Cast and crew data is not available in this install.'
PICK_PERSON = '_Pick a person to see their filmography._'
ROLES = ['All', 'director', 'actor']
FILM_COLUMNS = ['Year', 'Title', 'Type', 'Role', 'Industry', 'Where to watch']
PEOPLE_NAMES = {}  # qid -> name: people.filmography() does not return the person's name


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
                       info=None if roles else no_cast(people))


def no_cast(people):
    if not people.MAPPING.exists():
        return MISSING.format(what='Cast and crew data', cmd='python scripts/download_describe.py')
    return "No cast or crew found for this title, or Wikidata can't be reached right now."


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


def build_tab():
    gr.Markdown("An actor's or director's films and shows from around the world, and where to watch the ones we have.")
    who = gr.Dropdown(label='Actor or director', choices=[], filterable=True, info='Type at least 2 letters')
    who.key_up(suggest_people, None, who, trigger_mode='always_last', show_progress='hidden')
    filmography_view(who)

"""Describe a film tab: titles that match a sentence, streaming or not."""
from functools import partial

import gradio as gr
import pandas as pd

from mini_imdb.config import UNSURE_GAP
from mini_imdb.ui.common import MISSING, TYPES, types_arg, where_to_watch

EXAMPLES = ['a detective hunts a serial killer in Mumbai', 'a robot learns what friendship is',
            'a small-town team nobody believes in wins the championship']


def describe_md(text, type_filter, streaming, known=True, decade='Any', country='Any', k=10):
    from mini_imdb.search.describe import find
    if not (text or '').strip():
        return '_Describe the story in a sentence._'
    try:
        found = find(text, k, kind=(types_arg(type_filter) or [None])[0], streaming=streaming, known=known,
                     decade=None if decade == 'Any' else int(decade[:4]), country=None if country == 'Any' else country)
    except (ImportError, FileNotFoundError):
        return MISSING.format(what='The description search', cmd='pip install -r requirements.txt && python scripts/download_describe.py')
    out = []
    if len(found) >= 10 and found.score.iat[0] - found.score.iat[9] < UNSURE_GAP:
        when = ', or pick a decade in the filters, under “Released around”' if decade == 'Any' else ''
        out.append(f'_Several titles could fit. Try adding a name or a place{when}._')
    for n, r in enumerate(found.itertuples(), 1):
        year = f' ({int(r.year)})' if pd.notna(r.year) else ''
        where = where_to_watch(r.id) if pd.notna(r.id) else 'Not on Netflix, Prime Video or Disney+ in late 2021'
        about = f"{' '.join(r.summary.split())} [Wikipedia]({r.wikipedia_url})" if pd.notna(r.summary) else ', '.join(r.genres)
        out.append(f'**{n}. {r.title}**{year} · {r.type}  \n{where}  \n<small>{about}</small>')
    return '\n\n'.join(out) or '_Nothing matched these filters._'


def build_tab():
    from mini_imdb.search.describe import country_menu
    gr.Markdown("Can't remember the name? Describe the story. This searches over 200,000 films and shows, streaming or not.")
    text = gr.Textbox(label='What is it about?', placeholder=EXAMPLES[0], info='A sentence works better than single words')
    button = gr.Button('Find', variant='primary')
    with gr.Accordion('Filters: type, streaming, decade, country', open=False), gr.Row():
        kind = gr.Radio(TYPES, value='All', label='Type')
        streaming = gr.Checkbox(label='Only on Netflix, Prime Video or Disney+')
        known = gr.Checkbox(label='Prefer well-known titles', value=True)
        decade = gr.Dropdown(['Any'] + [f'{d}s' for d in range(2020, 1910, -10)], value='Any', label='Released around',
                             info='A best guess is fine')
        countries = country_menu()
        country = gr.Dropdown(['Any'] + countries, value='Any', label='Made in', visible=bool(countries),
                              info='Leave it if unsure')
    gr.Examples(EXAMPLES, text)
    out = gr.Markdown(elem_classes='cards')
    more = gr.Button('Show ten more', visible=False)
    inputs = [text, kind, streaming, known, decade, country]
    gr.on([text.submit, button.click, kind.change, streaming.change, known.change, decade.change, country.change],
          describe_md, inputs, out)
    more.click(partial(describe_md, k=20), inputs, out)
    out.change(lambda md: gr.Button(visible='**10. ' in md and '**11. ' not in md), out, more, show_progress='hidden')

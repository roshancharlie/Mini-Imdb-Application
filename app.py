"""Mini IMDb: search, 'you may also like', critically acclaimed, best watches, weekend playlist, cast and crew filmographies."""
import gradio as gr

from mini_imdb.ui import describe, lists, people, search
# apart from catalog and warm_up, the names below are only re-exported for tests/test_app.py
from mini_imdb.ui.common import catalog, warm_up
from mini_imdb.ui.people import (FILM_COLUMNS, NO_PEOPLE, PEOPLE_NAMES, PICK_PERSON, credits_choices, film_view,
                                 load_films, suggest_people)

CSS = """
/* Gradio's own help text and orange are too pale to read on white */
.gradio-container { --block-info-text-color: var(--neutral-600); --button-primary-background-fill: var(--primary-700);
  --button-primary-background-fill-hover: var(--primary-800); }
.dark .gradio-container, .gradio-container.dark { --block-info-text-color: var(--neutral-300); }
/* each title in a list is one paragraph with a <small> line: a card, side by side when there is room */
.cards .md { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr)); gap: 10px; }
.cards .md > * { grid-column: 1 / -1; margin: 0; }
.cards .md > p:has(> small) { grid-column: auto; padding: 10px 14px; border: 1px solid var(--border-color-primary);
  border-radius: 8px; line-height: 1.5; }
.cards small { font-size: 0.9em; }
"""

with gr.Blocks(title='Mini IMDb') as demo:
    gr.Markdown('# 🎬 Mini IMDb\nFind something to watch, and where. The streaming lists are from late 2021, '
                'so check the service before you rely on them.')
    with gr.Tab('Search'):
        search.build_tab(demo)

    with gr.Tab('Describe a film'):
        describe.build_tab()

    with gr.Tab('People'):
        people.build_tab()

    with gr.Tab('Critically acclaimed'):
        lists.acclaimed_tab(demo)

    with gr.Tab('Best watches for you'):
        lists.best_watches_tab(demo)

    with gr.Tab('Weekend playlist'):
        lists.playlist_tab(demo)

if __name__ == '__main__':
    demo.launch(prevent_thread_lock=True, css=CSS)
    warm_up()  # only once the page is up: run alongside launch(), it sometimes stalled the start by 15 s
    demo.block_thread()

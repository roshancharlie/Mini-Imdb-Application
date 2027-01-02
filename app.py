"""Mini IMDb: search, 'you may also like', critically acclaimed, best watches, weekend playlist, cast and crew filmographies."""
import gradio as gr

from mini_imdb.ui import describe, lists, people, search
# apart from catalog and warm_up, the names below are only re-exported for tests/test_app.py
from mini_imdb.ui.common import catalog, warm_up
from mini_imdb.ui.people import (FILM_COLUMNS, NO_PEOPLE, PEOPLE_NAMES, PICK_PERSON, credits_choices, film_view,
                                 load_films, suggest_people)

with gr.Blocks(title='Mini IMDb') as demo:
    gr.Markdown(f'# 🎬 Mini IMDb\nRecommendations come from {len(catalog()):,} movies and '
                'shows listed on Netflix, Prime Video and Disney+ in late 2021; check the service before you rely on it. '
                'Describe a film searches over 200,000, streaming or not.')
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
    demo.launch(prevent_thread_lock=True)
    warm_up()  # only once the page is up: run alongside launch(), it sometimes stalled the start by 15 s
    demo.block_thread()

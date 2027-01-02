"""Chats about films, turned into which catalogue films the same people like."""
import pandas as pd

from mini_imdb.data.catalog import load_catalog
from scripts.also_liked import in_catalogue, likes, scores


def chat(liked, named=None, disliked=()):
    answers = [{'movieId': f, 'liked': 1} for f in liked] + [{'movieId': f, 'liked': 0} for f in disliked]
    return {'movieMentions': [{'movieId': f, 'movieName': n} for f, n in (named or {}).items()],
            'respondentQuestions': [{**a, 'liked': 1} for a in answers], 'initiatorQuestions': answers}


def test_films_are_linked_by_who_likes_them():
    films = {'1': 'Inception (2010)', '2': 'Shutter Island (2010)', '3': 'Titanic (1997)', '4': 'Not In The App (1901)',
             '5': 'The Matrix (1999)'}
    chats = pd.DataFrame([chat('12', films), chat('14'), chat('45'), chat('1', disliked='3')])
    liked = likes(chats)
    assert '3' not in set(liked.film)  # the person's own "no" beats the other side's "yes"

    title = load_catalog().set_index('id').title
    table = scores(liked, in_catalogue(chats)).rename(index=title, columns=title)
    assert set(table.index) == {'Inception', 'Shutter Island', 'The Matrix'}  # nobody liked Titanic
    assert table['Inception'].idxmax() == 'Shutter Island'
    # linked only through film 4, which the app lacks
    assert table.loc['Inception', 'The Matrix'] > table.loc['Shutter Island', 'The Matrix']
    assert table.loc['Inception', 'Inception'] == 0

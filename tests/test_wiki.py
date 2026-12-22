"""No network except a localhost server that drips bytes."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from mini_imdb.data import wiki

TEXT = """Sholay is a 1975 film.

== Plot ==
=== Part one ===
Two thieves are hired.
=== Part two ===
They fight a bandit.

== Production ==
Shot in Karnataka.
"""


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(wiki, 'GAP', 0)
    monkeypatch.setattr(wiki, '_next', {})


class Reply:
    def __init__(self, data, status=200, headers=None):
        self.data, self.status_code, self.headers = data, status, headers or {}

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)


def serve(monkeypatch, *replies):
    """Answer requests.post with the replies in order; returns the list of bodies that were sent."""
    sent, queue = [], list(replies)

    def post(url, data, **_):
        sent.append(data)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, Reply) else Reply(reply)
    monkeypatch.setattr(wiki.requests, 'post', post)
    return sent


def test_section_tree_and_text_from_subsections():
    lead, sections = wiki.split_sections(TEXT)
    assert lead == 'Sholay is a 1975 film.'
    assert [(s.title, s.level) for s in sections] == [('Plot', 2), ('Production', 2)]
    assert [s.title for s in sections[0].subsections] == ['Part one', 'Part two']
    assert wiki.find_section(sections, 'synopsis', 'PLOT') == 'Two thieves are hired.\n\nThey fight a bandit.'
    assert wiki.find_section(sections, 'Part two') == 'They fight a bandit.'
    assert wiki.find_section(sections, 'Reception') is None
    # wikitext headings need no spaces and may carry comments
    assert wiki.find_section(wiki.split_sections('==कहानी== <!-- x -->\nपाठ')[1], 'कहानी') == 'पाठ'


def test_page_has_langlinks_and_follows_continue(monkeypatch):
    first = {'title': 'Sholay', 'extract': TEXT, 'fullurl': 'u', 'lastrevid': 7, 'langlinks': [{'lang': 'hi', 'title': 'शोले'}]}
    sent = serve(monkeypatch, {'continue': {'llcontinue': 'x'}, 'query': {'pages': [first]}},
                 {'query': {'pages': [{'title': 'Sholay', 'langlinks': [{'lang': 'ta', 'title': 'ஷோலே'}],
                                       'categories': [{'title': 'Category:1975 films'}]}]}})
    page = wiki.page('Sholay')
    assert page.langlinks == {'hi': 'शोले', 'ta': 'ஷோலே'} and page.categories == ['1975 films']
    assert (page.url, page.revid, page.summary) == ('u', 7, 'Sholay is a 1975 film.')
    assert page.section('Production') == 'Shot in Karnataka.' and sent[1]['llcontinue'] == 'x'


def test_missing_page_is_none(monkeypatch):
    serve(monkeypatch, {'query': {'pages': [{'title': 'Nope', 'missing': True}]}})
    assert wiki.page('Nope') is None


def test_pages_batches_by_50_and_maps_renamed_titles(monkeypatch):
    titles = [f't{i}' for i in range(51)]
    sent = serve(monkeypatch, {'query': {'normalized': [{'from': 't0', 'to': 'T0'}], 'redirects': [{'from': 'T0', 'to': 'Real'}],
                                         'pages': [{'title': 'Real'}]}},
                 {'query': {'pages': [{'title': 't50'}]}})
    got = wiki.pages(titles)
    assert [len(s['titles'].split('|')) for s in sent] == [50, 1]
    assert got['t0'].title == 'Real' and got['t1'] is None and got['t50'].title == 't50' and len(got) == 51


def test_category_members_recurse_without_repeats(monkeypatch):
    member = lambda title, ns=0: {'title': title, 'ns': ns}
    sent = serve(monkeypatch, {'query': {'categorymembers': [member('A'), member('Category:Sub', 14)]}},
                 {'query': {'categorymembers': [member('A'), member('B'), member('Category:Films', 14)]}})
    assert wiki.category_members('Films', depth=2) == ['A', 'B'] and len(sent) == 2


def test_retries_then_gives_up(monkeypatch):
    monkeypatch.setattr(wiki.time, 'sleep', lambda s: None)
    monkeypatch.setattr(wiki, '_next', type('NoWait', (dict,), {'get': lambda self, k, d=0: 0})())
    sent = serve(monkeypatch, Reply({}, 503), requests.ConnectionError(), {'ok': 1})
    assert wiki.get_json('https://x/api', post=True) == {'ok': 1} and len(sent) == 3
    serve(monkeypatch, Reply({}, 429), Reply({}, 429), Reply({}, 429))
    with pytest.raises(requests.HTTPError):
        wiki.get_json('https://x/api', post=True)
    serve(monkeypatch, {'error': {'code': 'bad'}})
    with pytest.raises(wiki.APIError):
        wiki.get_json('https://x/api', post=True)


def test_long_retry_after_fails_at_once_and_later_calls_do_not_ask(monkeypatch):
    sent = serve(monkeypatch, Reply({}, 429, {'retry-after': '47'}))
    with pytest.raises(requests.HTTPError):
        wiki.get_json('https://x/api', deadline=time.monotonic() + 5, post=True)
    with pytest.raises(wiki.Deadline):
        wiki.get_json('https://x/api', deadline=time.monotonic() + 5, post=True)
    assert len(sent) == 1


class Drip(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Length', '1000')
        self.end_headers()
        try:
            for _ in range(40):  # each byte arrives well within any per-read timeout
                self.wfile.write(b' ')
                self.wfile.flush()
                time.sleep(0.1)
        except OSError:
            pass

    def log_message(self, *args):
        pass


def test_deadline_holds_against_a_slow_drip():
    server = ThreadingHTTPServer(('127.0.0.1', 0), Drip)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    start = time.monotonic()
    try:
        with pytest.raises(requests.Timeout):
            wiki.get_json(f'http://127.0.0.1:{server.server_port}/', deadline=start + 0.5)
        assert time.monotonic() - start < 2
    finally:
        server.shutdown()
        server.server_close()

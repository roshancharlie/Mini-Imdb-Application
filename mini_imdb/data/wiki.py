"""A small client for the MediaWiki Action API (design learned from martin-majlis/Wikipedia-API, MIT).

No HTML scraping. Text is CC BY-SA 4.0: keep `url` and `revid` next to anything taken from a page.
Measured 2026-12: with a User-Agent that has no contact details Wikimedia allows about 10 requests a minute per IP,
then answers 429 with Retry-After. Batch up to 50 titles and set GAP for bulk work.
"""
import re
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import requests

# Wikimedia's User-Agent policy asks for contact details; adding them (and only here) raises the rate limit
UA = 'mini-imdb/2.0 (portfolio project)'
GAP = 0.25  # seconds between requests to one host; requests are serial, never parallel
HEADING = re.compile(r'^(={2,6})\s*(.+?)\s*\1\s*$')
# language names as Wikidata spells them -> Wikipedia code
LANGS = dict(pair.split(':') for pair in (
    'Hindi:hi Tamil:ta Telugu:te Malayalam:ml Kannada:kn Marathi:mr Bangla:bn Bengali:bn Punjabi:pa Gujarati:gu '
    'Urdu:ur Korean:ko Japanese:ja Spanish:es French:fr German:de Italian:it Turkish:tr Arabic:ar Indonesian:id '
    'Cantonese:zh Mandarin:zh Chinese:zh Portuguese:pt Russian:ru Thai:th Polish:pl Dutch:nl Swedish:sv '
    'Danish:da Norwegian:no Tagalog:tl Filipino:tl Hebrew:he English:en').split())
# plot headings per language, from counting the headings of real pages (2026-12 sample); 'overview' headings are left out
PLOT_HEADINGS = {
    'en': ('Plot', 'Plot summary', 'Synopsis', 'Premise', 'Storyline', 'Summary'),
    'hi': ('कथानक', 'कहानी', 'संक्षेप', 'सारांश', 'पटकथा', 'कथा', 'कथावस्तु'),
    'ta': ('கதைச்சுருக்கம்', 'கதைச் சுருக்கம்', 'கதை சுருக்கம்', 'கதை', 'கதைக்களம்', 'கதைக் களம்', 'கதைக்கரு'),
    'te': ('కథ', 'కథాంశం', 'కథా సంగ్రహం', 'కథనం', 'చిత్రకథ', 'కథా నేపథ్యం'),
    'ml': ('കഥ', 'കഥാസാരം', 'ഇതിവൃത്തം', 'കഥാതന്തു', 'കഥാസംഗ്രഹം', 'പ്രമേയം', 'കഥാംശം'),
    'kn': ('ಕಥೆ', 'ಕಥಾವಸ್ತು', 'ಕಥಾಹಂದರ', 'ಕಥಾ ಸಾರಾಂಶ'),
    'mr': ('कथानक', 'कथा'), 'bn': ('কাহিনী', 'কাহিনি', 'কাহিনিসংক্ষেপ', 'কাহিনী সংক্ষেপ', 'গল্প', 'কাহিনী-সংক্ষেপ'),
    'ko': ('줄거리', '시놉시스', '내용'), 'ja': ('あらすじ', 'ストーリー', '物語'),
    'es': ('Argumento', 'Sinopsis', 'Trama', 'Premisa', 'Resumen'),
    'fr': ('Synopsis', 'Résumé', 'Histoire', 'Intrigue'),
    'de': ('Handlung', 'Inhalt'), 'it': ('Trama',), 'pt': ('Enredo', 'Sinopse', 'Premissa', 'Trama'),
    'tr': ('Konu', 'Konusu', 'Hikâye', 'Öykü'), 'ar': ('القصة', 'قصة الفيلم', 'الأحداث', 'قصة المسلسل', 'القصه'),
    'id': ('Sinopsis', 'Alur', 'Alur cerita', 'Plot', 'Premis'), 'zh': ('剧情', '劇情', '故事大綱', '剧情简介', '劇情簡介'),
    'ru': ('Сюжет',), 'pl': ('Fabuła',), 'nl': ('Verhaal',), 'th': ('เรื่องย่อ', 'โครงเรื่อง')}

_next: dict[str, float] = {}


class Deadline(requests.Timeout):
    """The call did not finish in the time allowed."""


class APIError(requests.RequestException):
    """A 200 response that carries an error."""


def _within(fn, seconds: float):
    """fn() or Deadline after `seconds`. requests' timeout is per socket read, so a slow drip never trips it."""
    out = []

    def run():
        try:
            out.append((True, fn()))
        except BaseException as e:
            out.append((False, e))

    thread = threading.Thread(target=run, daemon=True)  # daemon: an abandoned read must not block exit
    thread.start()
    thread.join(max(seconds, 0))
    if not out:
        raise Deadline('deadline passed while waiting for the response')
    ok, value = out[0]
    if ok:
        return value
    raise value


def get_json(url: str, params: dict | None = None, deadline: float = float('inf'), tries: int = 3,
             post: bool = False) -> dict:
    """JSON from `url` before `deadline` (time.monotonic), retrying 429, 5xx, timeouts and dropped connections."""
    host = urlsplit(url).netloc
    for attempt in range(tries):
        start = max(time.monotonic(), _next.get(host, 0))
        if start >= deadline:
            raise Deadline(f'no time left for {host}')
        time.sleep(start - time.monotonic() if start > time.monotonic() else 0)
        _next[host] = time.monotonic() + GAP
        left = min(deadline - time.monotonic(), 90)
        wait = 2 ** attempt
        try:
            send = requests.post if post else requests.get
            r = _within(lambda: send(url, headers={'User-Agent': UA}, timeout=left,
                                     **{'data' if post else 'params': params}), left)
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                data = r.json()
                if isinstance(data, dict) and 'error' in data:
                    raise APIError(str(data['error'])[:300])
                return data
            wait = max(wait, float(r.headers.get('retry-after') or 0))
            _next[host] = time.monotonic() + wait  # later calls wait too, or fail fast on their own deadline
            failure = requests.HTTPError(f'{r.status_code} from {host}', response=r)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError,
                requests.exceptions.JSONDecodeError) as e:
            failure = e
        if attempt == tries - 1 or time.monotonic() + wait >= deadline:
            raise failure
        time.sleep(wait)


def query(lang: str = 'en', deadline: float = float('inf'), follow: bool = True, tries: int = 3, **params) -> dict:
    """The `query` object of action=query. follow=True merges every `continue` page (not for generators)."""
    params = {'action': 'query', 'format': 'json', 'formatversion': 2, 'redirects': 1, **params}
    out, pages, more = {}, {}, {}
    while more is not None:
        data = get_json(f'https://{lang}.wikipedia.org/w/api.php', params | more, deadline, tries, post=True)
        for key, value in data.get('query', {}).items():
            if key != 'pages':
                out[key] = out.get(key, []) + value if isinstance(value, list) else value
        for page in data.get('query', {}).get('pages', []):
            merged = pages.setdefault(page.get('title'), {})
            for key, value in page.items():
                merged[key] = merged.get(key, []) + value if isinstance(value, list) else value
        more = data.get('continue') if follow else None
    return out | {'pages': list(pages.values())}


@dataclass
class Section:
    title: str
    level: int
    text: str = ''
    subsections: list = field(default_factory=list)

    def full(self) -> str:
        """This section's text with its subsections' (many Plot sections keep everything in the children)."""
        return '\n\n'.join(filter(None, [self.text] + [s.full() for s in self.subsections]))


def split_sections(text: str) -> tuple[str, list[Section]]:
    """(lead, section tree) from `== heading ==` lines, in plain-text extracts or raw wikitext."""
    root = Section('', 1)
    stack, body = [root], []
    for line in re.sub(r'<!--.*?-->', '', text, flags=re.S).splitlines():
        m = HEADING.match(line.strip())
        if not m:
            body.append(line)
            continue
        stack[-1].text = '\n'.join(body).strip()
        body = []
        title = re.sub(r"<ref.*?(</ref>|/>)|\{\{.*?\}\}|'{2,}|\[\[|\]\]", '', m[2]).strip()
        section = Section(title, len(m[1]))
        while stack[-1].level >= section.level:
            stack.pop()
        stack[-1].subsections.append(section)
        stack.append(section)
    stack[-1].text = '\n'.join(body).strip()
    return root.text, root.subsections


def find_section(sections: list[Section], *names: str) -> str | None:
    """Text of the first of `names` that exists at any depth and is not empty."""
    flat, todo = {}, list(sections)
    while todo:
        s = todo.pop(0)
        flat.setdefault(s.title.casefold(), s)
        todo = s.subsections + todo
    return next((flat[n.casefold()].full() for n in names if n.casefold() in flat and flat[n.casefold()].full()), None)


@dataclass
class Page:
    title: str
    lang: str
    url: str
    revid: int | None
    text: str = ''  # plain text from page(), wikitext from pages(..., props='info|revisions')
    langlinks: dict = field(default_factory=dict)  # language -> title of the same article
    categories: list = field(default_factory=list)
    image: str | None = None  # free licence only; most film posters are not

    @property
    def summary(self) -> str:
        return split_sections(self.text)[0]

    @property
    def sections(self) -> list[Section]:
        return split_sections(self.text)[1]

    def section(self, *names: str) -> str | None:
        return find_section(self.sections, *names)


def _page(p: dict, lang: str) -> Page:
    revision = (p.get('revisions') or [{}])[0]
    return Page(p['title'], lang, p.get('fullurl', ''), revision.get('revid') or p.get('lastrevid'),
                p.get('extract') or revision.get('slots', {}).get('main', {}).get('content', ''),
                {x['lang']: x['title'] for x in p.get('langlinks', [])},
                [x['title'].split(':', 1)[-1] for x in p.get('categories', [])],
                p.get('thumbnail', {}).get('source'))


_PROPS = 'info|pageimages|categories|langlinks'


def _prop_params(props: str) -> dict:
    params = {'prop': props, 'inprop': 'url'}
    if 'pageimages' in props:
        params |= {'piprop': 'thumbnail', 'pithumbsize': 400, 'pilicense': 'free'}
    if 'categories' in props:
        params |= {'cllimit': 'max', 'clshow': '!hidden'}
    if 'langlinks' in props:
        params['lllimit'] = 'max'
    if 'revisions' in props:
        params |= {'rvprop': 'ids|content', 'rvslots': 'main'}
    if 'extracts' in props:  # MediaWiki returns full text for one page per request
        params |= {'explaintext': 1, 'exsectionformat': 'wiki'}
    return params


def page(title: str, lang: str = 'en', timeout: float = 20) -> Page | None:
    """One article with its plain text; None if it does not exist. Network failures raise requests errors."""
    found = query(lang, time.monotonic() + timeout, titles=title, **_prop_params('extracts|' + _PROPS))['pages']
    return _page(found[0], lang) if found and not (found[0].get('missing') or found[0].get('invalid')) else None


def pages(titles, lang: str = 'en', props: str = _PROPS, timeout: float = float('inf'),
          tries: int = 3) -> dict[str, Page | None]:
    """{requested title: Page or None}, 50 titles a request. Add 'revisions' to props for the wikitext."""
    titles, out = list(dict.fromkeys(titles)), {}
    deadline = time.monotonic() + timeout
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        got = query(lang, deadline, tries=tries, titles='|'.join(batch), **_prop_params(props))
        renamed = [{r['from']: r['to'] for r in got.get(key, [])} for key in ('normalized', 'redirects')]
        found = {p['title']: p for p in got['pages'] if not (p.get('missing') or p.get('invalid'))}
        for title in batch:
            target = title
            for step in renamed:
                target = step.get(target, target)
            out[title] = _page(found[target], lang) if target in found else None
    return out


def category_members(category: str, lang: str = 'en', depth: int = 0, timeout: float = 60) -> list[str]:
    """Article titles in a category, and in its subcategories down to `depth`, without repeats."""
    deadline = time.monotonic() + timeout
    start = category if category.startswith('Category:') else f'Category:{category}'
    seen, todo, out = {start}, [(start, 0)], {}
    while todo:
        name, level = todo.pop(0)
        for m in query(lang, deadline, list='categorymembers', cmtitle=name, cmlimit='max').get('categorymembers', []):
            if m['ns'] == 14 and level < depth and m['title'] not in seen:
                seen.add(m['title'])
                todo.append((m['title'], level + 1))
            elif m['ns'] == 0:
                out[m['title']] = None
    return list(out)


def search(text: str, lang: str = 'en', limit: int = 10, timeout: float = 20) -> list[str]:
    got = query(lang, time.monotonic() + timeout, follow=False, list='search', srsearch=text, srlimit=limit)
    return [r['title'] for r in got.get('search', [])]


def entities(qids, props: str = 'sitelinks', timeout: float = float('inf'), tries: int = 3) -> dict:
    """{qid: Wikidata entity} (CC0), 50 ids a request; `sitelinks` names each language's article."""
    qids, out = list(dict.fromkeys(qids)), {}
    deadline = time.monotonic() + timeout
    for i in range(0, len(qids), 50):
        data = get_json('https://www.wikidata.org/w/api.php', {
            'action': 'wbgetentities', 'format': 'json', 'ids': '|'.join(qids[i:i + 50]), 'props': props,
            'languages': 'en|mul'}, deadline, tries, post=True)
        out |= data.get('entities', {})
    return out


def sitelinks(entity: dict) -> dict:
    """{language: article title} from a Wikidata entity; other projects (commons, wikiquote) are dropped."""
    return {k[:-4].replace('_', '-'): v['title'] for k, v in entity.get('sitelinks', {}).items()
            if k.endswith('wiki') and k not in ('commonswiki', 'specieswiki', 'metawiki', 'simplewiki')}

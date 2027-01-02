"""Full-article facts from English Wikipedia (text CC BY-SA 4.0), via the keyless MediaWiki API."""
import re
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import quote

import mwparserfromhell

from mini_imdb.config import WIKIPEDIA_API as API
from mini_imdb.data.wikidata import fetch

SECTIONS = {'plot_text':  # not 'plot': that name hides pandas' DataFrame.plot
            r'plot( summary)?|premise|synopsis|storyline|summary',
            'reception': r'(critical )?(reception|response)|critical reaction|reviews',
            'production': r'production|development|filming',
            'release_text': r'release|box office|distribution|broadcast',
            'accolades': r'accolades|awards( and nominations)?|awards and honou?rs'}
INFOBOX = {'infobox_runtime': ('runtime',), 'infobox_country': ('country',), 'infobox_language': ('language',),
           'budget_text': ('budget',), 'box_office_text': ('gross',), 'infobox_based_on': ('based_on',),
           'infobox_music': ('music', 'composer'), 'infobox_cinematography': ('cinematography',),
           'infobox_studio': ('studio', 'production_companies', 'production_company', 'company'),
           'infobox_distributor': ('distributor', 'network'), 'infobox_release': ('released', 'first_aired')}
_LISTS = {'plainlist', 'flatlist', 'ubl', 'unbulleted list', 'hlist', 'bulleted list', 'nowrap', 'based on',
          'us$', 'inr', 'gbp', '£', 'eur', '€', 'jpy', '¥', 'cad', 'aud', 'krw', 'inrconvert', 'lang', 'small'}
_DATES = {'film date', 'start date', 'start date and age', 'release date', 'release date and age'}


def _template(t) -> str:
    """The text a reader would see for the templates infoboxes rely on; every other template is dropped."""
    name = str(t.name).strip().lower()
    params = [clean(str(p.value)) for p in t.params if not p.showkey]
    if name in _DATES:
        dates = [params[i:i + 3] for i in range(0, len(params), 4)]
        return '; '.join('-'.join(x.zfill(2) for x in d if x.isdigit()) for d in dates if d and d[0].isdigit())
    if name == 'convert':
        return ' '.join(params[:2])
    if name in _LISTS:
        prefix = {'us$': 'US$', 'inr': '₹', 'inrconvert': '₹', 'gbp': '£', '£': '£', 'eur': '€', '€': '€',
                  'jpy': '¥', '¥': '¥'}.get(name, '')
        if name == 'lang':
            params = params[1:]
        return prefix + ('; ' if name != 'based on' else ' by ').join(p for p in params if p)
    return ''


def clean(wikitext: str) -> str:
    """Wikitext -> plain text."""
    text = re.sub(r'<!--.*?-->|<ref[^>]*?/>|<ref[^>]*>.*?</ref>', '', wikitext, flags=re.S | re.I)
    text = re.sub(r'<br\s*/?>', '; ', text, flags=re.I)
    text = re.sub(r'^\s*\*+\s*', '; ', text, flags=re.M)
    code = mwparserfromhell.parse(text)
    for link in code.filter_wikilinks():
        if re.match(r'\s*(file|image|category):', str(link.title), re.I):
            try:
                code.remove(link)
            except ValueError:  # nested inside an already removed link
                pass
    for t in code.filter_templates(recursive=False):
        code.replace(t, _template(t))
    text = code.strip_code()
    text = re.sub(r'\n{3,}', '\n\n', re.sub(r'[ \t]+', ' ', text))
    text = re.sub(r'(?:;\s*){2,}', '; ', text)
    return text.strip(' ;\n')


def parse_article(wikitext: str) -> dict:
    code = mwparserfromhell.parse(wikitext)
    out = {'summary': clean(str(code.get_sections(levels=[], include_lead=True)[0])) or None}
    for column, pattern in SECTIONS.items():
        parts = []
        for section in code.get_sections(matches=rf'^\s*(?:{pattern})\s*$', flags=re.I, include_lead=False):
            headings = section.filter_headings()
            body = str(section)[len(str(headings[0])):]
            if not any(body in p for p in parts):
                parts.append(body)
        out[column] = '\n\n'.join(filter(None, map(clean, parts))) or None
    box = next((t for t in code.filter_templates(recursive=False)
                if str(t.name).strip().lower().startswith('infobox')), None)
    for column, names in INFOBOX.items():
        values = (clean(str(box.get(n).value)) for n in names if box is not None and box.has(n))
        found = next(filter(None, values), None)
        out[column] = found and re.sub(r'\s*\n\s*', '; ', found)
    cats = re.findall(r'\[\[\s*Category\s*:\s*([^\]|]+)', wikitext, flags=re.I)
    out['wiki_categories'] = [c.strip() for c in cats]
    return out


def wikipedia_articles(titles) -> dict:
    """{title: parsed article + wikipedia_url, wikipedia_revid}; 50 pages per request."""
    titles = sorted(set(titles))
    found = {}  # title -> (page title, revision)
    for start in range(0, len(titles), 50):
        batch = titles[start:start + 50]
        params = {'action': 'query', 'format': 'json', 'formatversion': 2, 'prop': 'revisions',
                  'rvprop': 'ids|content', 'rvslots': 'main', 'redirects': 1, 'titles': '|'.join(batch), 'maxlag': 5}
        renamed, pages, more = {}, {}, {}
        while more is not None:
            data = fetch(API, params | more, 'wikipedia')
            query = data['query']
            renamed |= {r['from']: r['to'] for r in query.get('normalized', []) + query.get('redirects', [])}
            pages |= {p['title']: p['revisions'][0] for p in query['pages'] if p.get('revisions')}
            more = data.get('continue')
        for title in batch:
            target = renamed.get(title, title)
            target = renamed.get(target, target)
            if target in pages:
                found[title] = target, pages[target]
        if start % 1000 == 0:
            print(f'wikipedia {start}/{len(titles)}', flush=True)
    with ProcessPoolExecutor() as pool:  # parsing wikitext costs far more than fetching it
        parsed = pool.map(parse_article, (rev['slots']['main']['content'] for _, rev in found.values()), chunksize=50)
        return {title: article | {'wikipedia_url': 'https://en.wikipedia.org/wiki/' + quote(target.replace(' ', '_')),
                                  'wikipedia_revid': rev['revid']}
                for (title, (target, rev)), article in zip(found.items(), parsed)}

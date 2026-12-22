"""Translate the catalogue's non-English titles and descriptions; write data/catalog_en.parquet.

    python -m scripts.translate_catalog [--dry-run]

title_en and description_en are empty where the original should be shown. lang_* is detect_lang()'s guess.
Safe to re-run: translations are cached, so each day's MyMemory quota goes to what is still missing.
"""
import argparse
import collections

import pandas as pd

from mini_imdb.data import translate
from mini_imdb.data.catalog import ROOT, load_catalog

OUT = ROOT / 'data' / 'catalog_en.parquet'
# Picked by hand from the titles with non-ASCII letters: only those where a literal translation helps a reader.
# Personal names, brands, obvious cognates ('Héroes') and titles with an English half are left out,
# as are five where MyMemory answered badly (اشتباك, الف مبروك, 마녀사냥, La Última Fiesta, Kaçak).
TITLES = {lang: titles.split('; ') for lang, titles in {
    'es': '7 años; Como caído del cielo; Cómo Sobrevivir Soltero; Diablo Guardián; Dueños del paraíso; '
          'El final del paraíso; El límite infinito; El patrón, radiografía de un crimen; El señor de los Cielos; '
          'El último testigo; Enemigo íntimo; La mansión de los horrores; '
          'Lo más sencillo es complicarlo todo; Lo que la vida me robó; Los Niños Héroes de Chapultepec; '
          'Los sonámbulos; Luis, el sabio del éxito; Mar de Plástico; Ni de coña; Pablo Escobar, el patrón del mal; '
          'Pasión Que Redime; Pasión de Gavilanes; Pequeñas Victorias; Perú: Tesoro escondido; Quién te cantará; '
          'Qué pena tu serie; Señora Acero; Si saben cómo me pongo ¿pá qué me invitan?; Sin Senos sí Hay Paraíso; '
          'Sin senos no hay paraíso',
    'tr': 'Ali Baba ve 7 Cüceler; Aşk Tesadüfleri Sever; Babam ve Oğlum; Babamın Ceketi; Dügün Dernek 2: Sünnet; '
          'Düğün Dernek; Ekşi Elmalar; Görümce; Hadi İnşallah; Hayat Öpücügü; Hükümet Kadin; Hükümet Kadin 2; '
          'Kaçak; Küçük Esnaf; Pek Yakında; Romantik Komedi 2: Bekarlığa Veda; Çarsi Pazar; '
          'Çok Filim Hareketler Bunlar; İstanbul Kırmızısı; Şubat',
    'pt': 'O Silêncio do Céu; Operações Especiais',
    'fr': 'Cézanne et moi; Elles étaient en guerre (1914-1918); Elles étaient en guerre 1939-1945',
    'de': '3 Türken & ein Baby',
    'sv': 'Jag älskar dig: En skilsmässokomedi',
    'is': 'Ég man þig',
    'ar': 'دفعة القاهرة',
    'ja': '忍者ハットリくん',
    'zh': 'Broker - 心跳源计划; 海的儿子',
    'ko': '반드시 잡는다; 최강전사 미니특공대 : 영웅의 탄생',
}.items()}


def main(dry_run: bool = False):
    cat = load_catalog()
    picked = {title: lang for lang, titles in TITLES.items() for title in titles}
    out = pd.DataFrame({'id': cat.id, 'title_en': None, 'description_en': None,
                        'lang_title': [picked.get(t) or translate.detect_lang(t) for t in cat.title],
                        'lang_description': [translate.detect_lang(d) for d in cat.description]})
    todo = {'title': [i for i, t in enumerate(cat.title) if t in picked],
            'description': [i for i, lang in enumerate(out.lang_description) if lang not in ('en', 'und')]}
    for field, rows in todo.items():
        lang_col = out[f'lang_{field}']
        rows.sort(key=lambda i: lang_col[i] not in translate.SCRIPTS.values())  # unreadable scripts first
        texts, langs = [cat[field][i] for i in rows], [lang_col[i] for i in rows]
        print(f'{field}: {len(rows)} to translate, {sum(map(len, texts))} characters, '
              f'{dict(collections.Counter(langs).most_common())}')
        if dry_run:
            print('  ' + ' | '.join(texts))
            continue
        english = translate.to_english(texts, langs)
        out.loc[rows, f'{field}_en'] = [e if e != t else None for e, t in zip(english, texts)]
        cache = translate.load_cache()
        cached = set(zip(cache.source, cache.src_lang))
        done = collections.Counter(lang for t, lang in zip(texts, langs) if (t, lang) in cached)
        left = [t for t, lang in zip(texts, langs) if (t, lang) not in cached]
        print(f'  translated {sum(done.values())} {dict(done)}, '
              f'left {len(left)} ({sum(map(len, left))} characters)')
    if not dry_run:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(OUT, index=False)
        print(f'wrote {OUT} ({len(out)} rows)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='list what would be sent, send nothing')
    main(parser.parse_args().dry_run)

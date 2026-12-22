"""Language of a text with fastText's lid.176 model, run in NumPy (no fastText install needed).

The model (Facebook, CC BY-SA 3.0, 126 MB) is downloaded once into data/models; without it lang() returns None.
lid.176 is a supervised fastText model: the mean of the word and character n-gram vectors, scored by a
hierarchical softmax over 176 languages.
"""
import re
import struct
from functools import lru_cache

import numpy as np

from mini_imdb.data.catalog import ROOT

MODEL = ROOT / 'data' / 'models' / 'lid.176.bin'
URL = 'https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin'
SPACE = re.compile(rb'[ \n\r\t\v\f\0]+')  # fastText's word separators
EOS = b'</s>'


def _hash(word: bytes) -> int:
    """FNV-1a over the bytes read as signed chars, as fastText does."""
    h = 2166136261
    for b in word:
        h = ((h ^ ((b - 256 if b > 127 else b) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def _ngrams(word: bytes, minn: int, maxn: int):
    """Character n-grams of '<word>', counted in UTF-8 characters; the bare '<' and '>' are left out."""
    starts = [i for i, b in enumerate(word) if b & 0xC0 != 0x80]
    for a, i in enumerate(starts):
        for n in range(minn, maxn + 1):
            if a + n > len(starts):
                break
            j = starts[a + n] if a + n < len(starts) else len(word)
            if not (n == 1 and (i == 0 or j == len(word))):
                yield word[i:j]


class Model:
    def __init__(self, data: bytes):
        magic, version = struct.unpack_from('<ii', data, 0)
        args = struct.unpack_from('<12id', data, 8)
        dim, ngram_words, loss, self.bucket, self.minn, self.maxn = args[0], args[5], args[6], *args[8:11]
        if (magic, version, loss, ngram_words) != (793712314, 12, 1, 1):
            raise ValueError('not a fastText v12 hierarchical-softmax model without word n-grams')
        pos = 8 + struct.calcsize('<12id')
        size, self.nwords, nlabels, _, pruned = struct.unpack_from('<iiiqq', data, pos)
        pos += struct.calcsize('<iiiqq')
        self.ids, self.labels, counts = {}, [], []
        for i in range(size):
            end = data.index(b'\0', pos)
            word, (count, kind) = data[pos:end], struct.unpack_from('<qb', data, end + 1)
            pos = end + 10
            if kind == 0:
                self.ids[word] = i
            else:
                self.labels.append(word.decode().removeprefix('__label__'))
                counts.append(count)
        pruned = max(pruned, 0)  # -1: not pruned
        pairs = struct.unpack_from(f'<{2 * pruned}i', data, pos)
        pos += 8 * pruned
        self.pruned = dict(zip(pairs[::2], pairs[1::2])) if pruned > 0 else None
        self.input, pos = self._matrix(data, pos)
        self.output, _ = self._matrix(data, pos)
        self._tree(counts)

    @staticmethod
    def _matrix(data: bytes, pos: int):
        if data[pos]:
            raise ValueError('quantized models (.ftz) are not supported: use lid.176.bin')
        m, n = struct.unpack_from('<qq', data, pos + 1)
        start = pos + 17
        return np.frombuffer(data, '<f4', m * n, start).reshape(m, n), start + 4 * m * n

    def _tree(self, counts):
        """fastText's Huffman tree over the labels, which the dictionary keeps sorted by count, most first."""
        k = len(counts)
        count = list(counts) + [1e15] * (k - 1)
        self.left, self.right = [-1] * (2 * k - 1), [-1] * (2 * k - 1)
        leaf, node = k - 1, k
        for i in range(k, 2 * k - 1):
            pick = []
            for _ in range(2):
                if leaf >= 0 and count[leaf] < count[node]:
                    pick.append(leaf)
                    leaf -= 1
                else:
                    pick.append(node)
                    node += 1
            self.left[i], self.right[i] = pick
            count[i] = count[pick[0]] + count[pick[1]]

    def _rows(self, word: bytes) -> list[int]:
        rows = [self.ids[word]] if word in self.ids else []
        if word != EOS:
            for g in _ngrams(b'<' + word + b'>', self.minn, self.maxn):
                h = _hash(g) % self.bucket
                if self.pruned is None:
                    rows.append(self.nwords + h)
                elif h in self.pruned:
                    rows.append(self.nwords + self.pruned[h])
        return rows

    def predict(self, text: str) -> tuple[str, float]:
        """(language code, probability) of the best language."""
        words = [w for w in SPACE.split(text.encode()) if w] + [EOS]
        rows = [r for w in words for r in self._rows(w)]
        hidden = self.input[rows].mean(axis=0)
        k = len(self.labels)
        best = (-np.inf, 0)

        def walk(node, score):  # depth-first; a branch that already scores below the best cannot win
            nonlocal best
            if score <= best[0]:
                return
            if self.left[node] == -1:
                best = (score, node)
                return
            f = 1 / (1 + np.exp(-float(self.output[node - k] @ hidden)))
            walk(self.left[node], score + np.log(1 - f + 1e-5))
            walk(self.right[node], score + np.log(f + 1e-5))

        walk(2 * k - 2, 0.0)
        return self.labels[best[1]], min(1.0, float(np.exp(best[0])))  # the 1e-5 per tree step can pass 1


@lru_cache(maxsize=1)
def _model() -> Model | None:
    try:
        return Model(MODEL.read_bytes())
    except OSError:
        return None


def lang(text: str) -> tuple[str, float] | None:
    """(ISO 639 code, probability), or None when the model is not downloaded or the text is blank."""
    model = _model()
    return model.predict(text) if model and str(text).strip() else None


def download():
    """Fetch lid.176.bin into data/models (once)."""
    import requests
    if MODEL.exists():
        return
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    part = MODEL.with_suffix('.part')
    with requests.get(URL, stream=True, timeout=60, headers={'User-Agent': 'mini-imdb/2.0 (portfolio project)'}) as r:
        r.raise_for_status()
        with open(part, 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.replace(MODEL)


if __name__ == '__main__':
    download()

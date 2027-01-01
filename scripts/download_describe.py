"""Download what the "Describe a film" tab needs into data/describe/ (about 330 MB, once; no torch) and index its words.

    python scripts/download_describe.py

Titles and vectors come from https://huggingface.co/datasets/roshanmlds/mini-imdb-streaming-titles (CC BY-SA 4.0), the model
from https://huggingface.co/BAAI/bge-small-en-v1.5 (MIT).
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.search.describe import FOLDER, build_keywords  # noqa: E402

DATASET, MODEL = 'roshanmlds/mini-imdb-streaming-titles', 'BAAI/bge-small-en-v1.5'
FILES = [(MODEL, 'model', 'onnx/model.onnx'), (MODEL, 'model', 'tokenizer.json'),
         (DATASET, 'dataset', 'app/vectors.npy'), (DATASET, 'dataset', 'app/titles.parquet')]


def main():
    from huggingface_hub import hf_hub_download
    FOLDER.mkdir(parents=True, exist_ok=True)
    for repo, kind, name in FILES:
        target = FOLDER / Path(name).name
        part = target.with_name(target.name + '.part')  # an interrupted copy must not look finished
        shutil.copyfile(hf_hub_download(repo, name, repo_type=kind), part)
        part.replace(target)
        print(f'saved {target}')
    build_keywords()
    print(f"saved {FOLDER / 'keywords.npz'}")


if __name__ == '__main__':
    main()

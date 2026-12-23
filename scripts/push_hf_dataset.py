"""Upload data/hf/ to a Hugging Face dataset repo (needs `hf auth login` or HF_TOKEN).

Usage: python scripts/push_hf_dataset.py --repo-id <user/name> [--private]
"""
import argparse
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / 'data' / 'hf'
FILES = ['README.md', 'titles.parquet', 'embeddings.parquet', 'expanded.parquet']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--private', action='store_true')
    args = parser.parse_args(argv)
    missing = [f for f in FILES if not (FOLDER / f).exists()]
    if missing:
        parser.error(f'run scripts/build_hf_dataset.py first; missing {missing}')

    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    api.create_repo(args.repo_id, repo_type='dataset', private=args.private, exist_ok=True)
    # exist_ok keeps an existing repo's visibility, so --private would silently not apply to a public one
    if args.private and not api.repo_info(args.repo_id, repo_type='dataset').private:
        parser.error(f'{args.repo_id} already exists and is public; nothing uploaded')
    card = (FOLDER / 'README.md').read_text(encoding='utf-8').replace('<repo-id>', args.repo_id)
    files = {'README.md': card.encode(), **{f: str(FOLDER / f) for f in FILES[1:]}}
    api.create_commit(repo_id=args.repo_id, repo_type='dataset', commit_message='Update dataset',
                      operations=[CommitOperationAdd(name, source) for name, source in files.items()])
    print(f'https://huggingface.co/datasets/{args.repo_id}')


if __name__ == '__main__':
    main()

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, hf_hub_url

from . import data


def verify(path, expected):
    return path.is_file() and data.sha(path) == expected


def main(check_only):
    for line in Path(__file__).with_name('SHA256SUMS').read_text().splitlines():
        digest, relpath = line.split()
        path = Path(relpath)
        root, group, *name = path.parts
        repo, revision = data.REVISIONS[group]
        source = dict(repo_id=repo, revision=revision, filename='/'.join(name), endpoint='https://huggingface.co')
        if not verify(path, digest):
            if check_only:
                raise ValueError(f'Missing or corrupted file {path}')
            hf_hub_download(**source, local_dir=Path(root, group), token=False, force_download=path.exists())
            if not verify(path, digest):
                raise ValueError(f'SHA256 mismatch for {path}')
        print(digest, path, hf_hub_url(**source), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    main(parser.parse_args().check_only)

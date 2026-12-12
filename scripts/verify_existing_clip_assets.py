"""Verify existing CLIP text assets on CPU without downloading or changing them."""

import argparse
import gzip
import hashlib
from pathlib import Path


MODEL_SHA256 = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'


def verify_assets(cache, expected_sha256=MODEL_SHA256):
    cache = Path(cache).expanduser()
    model = cache / 'ViT-B-32.pt'
    bpe = cache / 'bpe_simple_vocab_16e6.txt.gz'
    for path in (model, bpe):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Existing CLIP asset is missing or empty: ' + str(path))
    digest = hashlib.sha256()
    with model.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise ValueError('Existing CLIP model SHA256 differs from the official ViT-B/32: ' + str(model))
    with gzip.open(bpe, 'rt', encoding='utf-8') as stream:
        lines = stream.read().splitlines()
    if len(lines) < 48895:
        raise ValueError('Existing CLIP BPE vocabulary is truncated: ' + str(bpe))
    return dict(cache=str(cache), model=str(model.resolve()), bytes=model.stat().st_size,
                sha256=digest.hexdigest(), bpe=str(bpe.resolve()), bpe_lines=len(lines))


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path.home() / '.cache/clip')
    args = parser.parse_args()
    print('PASS: existing CLIP assets; no download; ' + json.dumps(verify_assets(args.cache_dir)))


if __name__ == '__main__':
    main()

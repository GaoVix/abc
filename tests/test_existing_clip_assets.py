"""Asset checks must reuse old CLIP files without rewriting or downloading."""

import gzip
import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.verify_existing_clip_assets import verify_assets


class ExistingClipAssetsTests(unittest.TestCase):
    def fixture(self, root):
        model = root / 'ViT-B-32.pt'
        model.write_bytes(b'existing-model')
        bpe = root / 'bpe_simple_vocab_16e6.txt.gz'
        with gzip.open(bpe, 'wt') as stream:
            stream.write('#version: 0.2\n' + 'a b\n' * 48895)
        return model, bpe

    def test_valid_symlinked_assets_are_checked_without_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / 'old';old.mkdir()
            files = self.fixture(old)
            cache = root / 'cache';cache.mkdir()
            for path in files:
                (cache / path.name).symlink_to(path)
            before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in files]
            result = verify_assets(cache, hashlib.sha256(files[0].read_bytes()).hexdigest())
            self.assertEqual(result['model'], str(files[0].resolve()))
            self.assertEqual(before, [(p.read_bytes(), p.stat().st_mtime_ns) for p in files])

    def test_zero_byte_model_is_rejected_and_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, _ = self.fixture(root)
            model.write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'missing or empty'):
                verify_assets(root)
            self.assertEqual(model.read_bytes(), b'')

    def test_nonempty_corrupt_model_is_rejected_by_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'SHA256 differs'):
                verify_assets(root)

    def test_truncated_vocabulary_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, bpe = self.fixture(root)
            with gzip.open(bpe, 'wt') as stream:
                stream.write('truncated\n')
            with self.assertRaisesRegex(ValueError, 'vocabulary is truncated'):
                verify_assets(root, hashlib.sha256(model.read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()

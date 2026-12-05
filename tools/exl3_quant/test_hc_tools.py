"""HC CLI and bounded CPU runner contracts; standard library only."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import hashlib
import json


REPO = Path(__file__).resolve().parents[2]
HC_FIXTURES = REPO / 'tools/exl3_quant/hc/fixtures'


class HcTools(unittest.TestCase):
    def test_retained_capture_cache_requires_qualified_binary(self):
        with patch.object(sys, 'path', [str(REPO), *sys.path]):
            from tools.exl3_quant.hc.prepare_capture import cache_provenance
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); objects = root / 'objects'; objects.mkdir()
            reference = root / 'reference'; receipt = root / 'result.json'
            payload = b'synthetic retained binary'
            (objects / 'gufo').write_bytes(payload); reference.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            receipt.write_text(json.dumps({'trees': {'C': '12345678 source sha256 ' + digest}}))
            self.assertEqual(cache_provenance(objects, reference, receipt, '12345678abcd')['cache_binary_sha256'], digest)
            # A later base is proven by its reference binary alone.
            self.assertIsNone(cache_provenance(objects, reference, None, '12345678abcd')['receipt'])
            reference.write_bytes(b'different')
            with self.assertRaises(ValueError):
                cache_provenance(objects, reference, receipt, '12345678abcd')
            with self.assertRaises(ValueError):
                cache_provenance(objects, reference, None, '12345678abcd')

    def base_fixture(self):
        # Byte copies of the recorded base revision's files, committed so the
        # anchor checks need no repository history (pinned container, worktree
        # links, source archives).
        origin = json.loads((REPO / 'tools/exl3_quant/hc/ORIGIN.json').read_text())
        base = origin['retarget']['new_base']
        root = HC_FIXTURES / base
        source = json.loads((root / 'SOURCE.json').read_text())
        self.assertTrue(source['revision'].startswith(base))
        return base, root, source

    def test_base_fixture_matches_recorded_digests(self):
        _, root, source = self.base_fixture()
        for rel, digest in source['sha256'].items():
            self.assertEqual(hashlib.sha256((root / rel).read_bytes()).hexdigest(), digest, rel)

    def test_base_fixture_matches_repository_history(self):
        base, root, source = self.base_fixture()
        for rel in source['sha256']:
            try:
                shown = subprocess.run(['git', '-C', str(REPO), 'show', f'{source["revision"]}:{rel}'],
                                       capture_output=True)
            except FileNotFoundError:
                self.skipTest('git is not installed here')
            if shown.returncode != 0:
                self.skipTest(f'revision {base} is not readable here: '
                              + shown.stderr.decode(errors='replace').strip())
            self.assertEqual(shown.stdout, (root / rel).read_bytes(), rel)

    def check_instrument(self, module, files, hook, marker, saves):
        # The tools instrument a `git archive` of an explicit revision, so
        # check the anchors against the recorded base revision, not the
        # working tree: each patch point matches exactly once, and a second
        # run fails before writing anything.
        with patch.object(sys, 'path', [str(REPO), *sys.path]):
            instrument = __import__('tools.exl3_quant.hc.' + module,
                                    fromlist=['instrument']).instrument
        _, fixture, source = self.base_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in files:
                self.assertIn(rel, source['sha256'])
                target = root / rel; target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((fixture / rel).read_bytes())
            changed = instrument(root)
            self.assertEqual(set(changed), set(files) | {hook})
            hc = (root / files[0]).read_text()
            self.assertIn(marker, hc)
            # The down input and both up branches.
            self.assertEqual(hc.count(saves), 3)
            self.assertIn('!session.activation_observer_ && !gufo_hc_',
                          (root / files[1]).read_text())
            # The B10 mixer weights: load-time Q8_0, not the fp16 default.
            probe = (root / files[-1]).read_text()
            self.assertIn('q::HcMode::kQ8', probe)
            self.assertNotIn('q::kDefaultHcMode', probe)
            before = {rel: (root / rel).read_bytes() for rel in files}
            with self.assertRaises(ValueError):
                instrument(root)
            self.assertEqual(before, {rel: (root / rel).read_bytes() for rel in files})

    def test_capture_patch_supported_layout_and_fail_before_writing(self):
        self.check_instrument(
            'prepare_capture',
            ['src/models/qwen38_flash_next/runtime/executor_hc.cpp',
             'src/models/qwen38_flash_next/runtime/executor_forward.cpp',
             'tests/models/qwen38_flash_next/rq_logits_probe.cpp'],
            'hc_capture_experiment.hpp', 'pilot expected first attention',
            'gufo_hc_capture::Save(')

    def test_all_capture_patch_supported_layout_and_fail_before_writing(self):
        self.check_instrument(
            'prepare_all_capture',
            ['src/models/qwen38_flash_next/runtime/executor_hc.cpp',
             'src/models/qwen38_flash_next/runtime/executor_forward.cpp',
             'src/models/qwen38_flash_next/runtime/executor_batch.cpp',
             'tests/models/qwen38_flash_next/rq_logits_probe.cpp'],
            'hc_all_experiment.hpp', 'unsupported active HC capture route',
            'gufo_hc_all::Save(')

    def test_namespace_help_without_optional_dependencies(self):
        result = subprocess.run([sys.executable, '-B', '-S', '-m', 'tools.exl3_quant.hc', '--help'],
                                cwd=REPO, capture_output=True, text=True, check=True)
        self.assertIn('inventory,quantize,refine', result.stdout)

    def check_module(self):
        # Hosted discovery may not have the repository root on sys.path.
        with patch.object(sys, 'path', [str(REPO), *sys.path]):
            import tools.exl3_quant.hc.check as check
        return check

    def test_runner_refuses_existing_output_and_cleans_owned_timeout(self):
        check = self.check_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(check.subprocess, 'run') as run:
                with self.assertRaises(FileExistsError):
                    check.main(['--output', str(root)])
                run.assert_not_called()
            calls = []

            def fake_run(argv, **kwargs):
                calls.append(argv)
                if argv[:2] == ['docker', 'run']:
                    self.assertNotIn('--device', argv)
                    self.assertIn('readonly', ' '.join(argv))
                    raise subprocess.TimeoutExpired(argv, 120)
                return subprocess.CompletedProcess(argv, 0, stdout='', stderr='')

            with patch.object(check.subprocess, 'run', side_effect=fake_run):
                with self.assertRaises(subprocess.TimeoutExpired):
                    check.main(['--output', str(root / 'new')])
            name = calls[0][calls[0].index('--name') + 1]
            self.assertTrue(name.startswith('gufo-hc-cpu-'))
            self.assertEqual(calls[1], ['docker', 'rm', '-f', name])


if __name__ == '__main__':
    unittest.main()

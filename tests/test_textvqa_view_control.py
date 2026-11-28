import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import PIL

from core.multimodal.schema import GenerationResponse, MultimodalSample
from core.multimodal.textvqa_view_control import make_control_views, run_shard, vote
from scripts.audit_textvqa_view_control import audit_shards


class Backend:
    model_name = 'fixture-model'
    def __init__(self): self.calls = []
    def generate(self, system, user, image_paths, sampling):
        self.calls.append((system, user, list(image_paths), sampling))
        return GenerationResponse('Observed: red label\nReasoning: visible.\nFinal answer: red',
                                  prompt_tokens=10, completion_tokens=4,
                                  latency_seconds=0.01, finish_reason='stop')


class ViewControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name); self.root = root
        self.samples = []
        for n in range(2):
            image = Image.new('RGB', (18, 12))
            image.putdata([((x * 67 + y * 11 + n) % 256,
                            (x * 19 + y * 71) % 256, (x * 23 + y * 37) % 256)
                           for y in range(12) for x in range(18)])
            path = root / f'{n}.jpg'; image.save(path, format='JPEG')
            self.samples.append(MultimodalSample(str(n), 'textvqa', f'Question {n}?', (str(path),)))
        self.config = {'input_sha256': 'source', 'model': 'fixture-model', 'model_revision': 'model',
            'source_fingerprint': 'code', 'stack_id': 'stack', 'weight_manifest_sha256': 'weights',
            'seed': 0, 'limit': 2, 'shard_count': 2, 'shard_index': 0, 'device_id': 0,
            'pillow_version': PIL.__version__}

    def test_png_pixels_and_transform_tampering(self):
        paths, report = make_control_views(self.samples[0].image_paths, self.root/'views', '0')
        self.assertEqual(report[0]['views']['png']['changed_pixels'], 0)
        self.assertGreater(report[0]['views']['contrast']['changed_pixels'], 0)
        with Image.open(paths['png'][0]) as image:
            changed = image.copy(); changed.putpixel((0, 0), (0, 0, 0)); changed.save(paths['png'][0])
        with self.assertRaisesRegex(ValueError, 'differs'):
            make_control_views(self.samples[0].image_paths, self.root/'views', '0', require_existing=True)

    def test_source_metadata_is_recorded_without_claiming_server_tensor_equality(self):
        exif = Image.Exif(); exif[274] = 6
        path = self.root / 'with_metadata.jpg'
        Image.new('RGB', (8, 4), 'red').save(path, format='JPEG', exif=exif,
                                             icc_profile=b'fixture-profile')
        _, records = make_control_views([str(path)], self.root/'meta_views', 'metadata')
        source = records[0]
        self.assertEqual((source['source_format'], source['source_mode'], source['exif_orientation']),
                         ('JPEG', 'RGB', 6))
        self.assertTrue(source['icc_present'])
        self.assertEqual(len(source['icc_sha256']), 64)
        self.assertEqual(source['views']['png']['changed_pixels'], 0)

    def test_shards_resume_trace_and_mixed_reuse(self):
        backends = [Backend(), Backend()]
        for shard in (0, 1):
            run_shard(backends[shard], self.samples, self.root/'out', {**self.config, 'shard_index': shard, 'device_id': shard})
            self.assertEqual(len(backends[shard].calls), 9)
        report, rows = audit_shards(self.root/'out', self.samples, 2, 2)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['changed_pixels']['png'], 0)
        self.assertEqual(rows[0]['arms']['mixed']['candidate_names'], ['greedy', 'unsharp_1', 'contrast_2'])
        self.assertEqual(rows[0]['candidates']['jpeg_1']['sampling']['seed'], rows[0]['candidates']['png_1']['sampling']['seed'])
        later = Backend(); run_shard(later, self.samples, self.root/'out', self.config)
        self.assertEqual(later.calls, [])
        with self.assertRaisesRegex(ValueError, 'resume'):
            run_shard(Backend(), self.samples, self.root/'out', {**self.config, 'seed': 9})

    def test_vote_validity_and_all_invalid_fallback(self):
        candidates = [{'name': 'g', 'answer': 'x', 'format_ok': False},
                      {'name': 'a', 'answer': 'x', 'format_ok': True},
                      {'name': 'b', 'answer': 'y', 'format_ok': True}]
        self.assertEqual(vote(candidates)['selected_name'], 'a')
        for c in candidates: c['format_ok'] = False
        self.assertEqual(vote(candidates)['selected_name'], 'g')

    def test_audit_rejects_tampered_request(self):
        for shard in (0, 1): run_shard(Backend(), self.samples, self.root/'out', {**self.config, 'shard_index': shard, 'device_id': shard})
        path = self.root/'out'/'shard-000-of-002'/'row-000000.json'
        row = json.loads(path.read_text()); row['candidates']['contrast_1']['sampling']['seed'] = 999
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, 'request mismatch'):
            audit_shards(self.root/'out', self.samples, 2, 2)


if __name__ == '__main__': unittest.main()

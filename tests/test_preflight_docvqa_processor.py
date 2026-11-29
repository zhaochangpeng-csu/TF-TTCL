import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.preflight_docvqa_processor import image_tokens, inspect_rows


class Grid:
    def tolist(self):
        return [[1, 28, 28]]


class Processor:
    merge_size = 2

    def __init__(self):
        self.calls = 0

    def __call__(self, *, images, return_tensors):
        self.calls += 1
        assert len(images) == 1 and images[0].mode == 'RGB'
        assert return_tensors == 'pt'
        return {'image_grid_thw': Grid()}


class PreflightTests(unittest.TestCase):
    def test_grid_to_visual_tokens_and_bad_grid(self):
        self.assertEqual(image_tokens([1, 28, 28], 2), 196)
        for grid, merge in [([1, 3, 4], 2), ([0, 4, 4], 2), ([1, 4], 2), ([1, 4, 4], 0)]:
            with self.assertRaises(ValueError):
                image_tokens(grid, merge)

    def test_overflow_unknown_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new('RGB', (20, 30)).save(root / 'page.png')
            processor = Processor()
            rows = [{'id': 'a', 'question': 'q', 'image_paths': ['page.png']},
                    {'id': 'b', 'question': 'q2', 'image_paths': ['page.png']}]
            checked = inspect_rows(rows, root, processor, 205, 10, 10000)
            self.assertEqual(processor.calls, 1)
            self.assertEqual(checked[0]['pages'][0]['original_size_wh'], [20, 30])
            self.assertEqual(checked[0]['image_tokens'], 196)
            self.assertEqual(checked[0]['capacity'], 'lower_bound_overflow')
            checked = inspect_rows(rows[:1], root, processor, 206, 10, 10000)
            self.assertEqual(checked[0]['capacity'], 'unknown')

    def test_labels_duplicates_and_pixel_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new('RGB', (20, 30)).save(root / 'page.png')
            row = {'id': 'a', 'question': 'q', 'image_paths': ['page.png']}
            with self.assertRaises(ValueError):
                inspect_rows([{**row, 'answers': ['secret']}], root, Processor(), 32768, 512, 100)
            with self.assertRaises(ValueError):
                inspect_rows([row, row], root, Processor(), 32768, 512, 10000)
            result = inspect_rows([row], root, Processor(), 32768, 512, 100)
            self.assertEqual(result[0]['capacity'], 'unknown_preflight_error')
            self.assertIn('pixel cap', result[0]['pages'][0]['error'])


if __name__ == '__main__':
    unittest.main()

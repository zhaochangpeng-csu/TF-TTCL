import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scripts.check_textvqa_view_processor import compare_pair


class Processor:
    def __call__(self, images, return_tensors):
        self.last = return_tensors
        return {'pixel_values': np.asarray(images[0]), 'image_grid_thw': np.asarray([[1, 2, 2]])}


class ViewProcessorTests(unittest.TestCase):
    def test_equal_decoded_inputs_and_mismatch_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            jpeg, png = Path(tmp)/'source.jpg', Path(tmp)/'equivalent.png'
            Image.new('RGB', (8, 8), (19, 41, 83)).save(jpeg, format='JPEG')
            with Image.open(jpeg) as image: image.convert('RGB').save(png, format='PNG')
            result = compare_pair(Processor(), jpeg, png)
            self.assertEqual(result['image_grid_thw']['shape'], [1, 3])
            self.assertEqual(result['pixel_values']['shape'], [8, 8, 3])
            Image.new('RGB', (8, 8), 'white').save(png, format='PNG')
            with self.assertRaisesRegex(ValueError, 'pixels differ'):
                compare_pair(Processor(), jpeg, png)

    def test_processor_tensor_mismatch_rejected(self):
        class Broken(Processor):
            def __init__(self): self.n = 0
            def __call__(self, images, return_tensors):
                result = super().__call__(images, return_tensors); self.n += 1
                if self.n == 2: result['image_grid_thw'][0, 0] = 3
                return result
        with tempfile.TemporaryDirectory() as tmp:
            jpeg, png = Path(tmp)/'source.jpg', Path(tmp)/'equivalent.png'
            Image.new('RGB', (8, 8), 'red').save(jpeg, format='JPEG')
            with Image.open(jpeg) as image: image.convert('RGB').save(png, format='PNG')
            with self.assertRaisesRegex(ValueError, 'tensor mismatch'):
                compare_pair(Broken(), jpeg, png)


if __name__ == '__main__': unittest.main()

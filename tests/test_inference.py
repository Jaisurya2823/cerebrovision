import io
import unittest
from unittest.mock import patch

import torch
from PIL import Image

import inference
from inference import InvalidImageError, predict_image


def image_bytes(image_format="PNG", size=(32, 32)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color=(80, 120, 160)).save(buffer, format=image_format)
    return buffer.getvalue()


class FakeModel:
    def __call__(self, _image_tensor):
        return torch.tensor([[10.0, 0.1, 0.9, 0.2]])


class InferenceTests(unittest.TestCase):
    def test_prediction_ignores_untrained_class_zero(self):
        with patch.object(inference, "_load_model", return_value=(FakeModel(), torch.device("cpu"))):
            prediction = predict_image(image_bytes())

        self.assertEqual(prediction.class_id, 2)
        self.assertEqual(prediction.label, "Glioma")
        self.assertEqual(prediction.mime_type, "image/png")

    def test_rejects_non_image_before_loading_model(self):
        with patch.object(inference, "_load_model") as load_model:
            with self.assertRaises(InvalidImageError):
                predict_image(b"not an image")

        load_model.assert_not_called()

    def test_rejects_unsupported_image_format(self):
        with patch.object(inference, "_load_model") as load_model:
            with self.assertRaisesRegex(InvalidImageError, "Only PNG and JPEG"):
                predict_image(image_bytes("GIF"))

        load_model.assert_not_called()

    def test_rejects_images_over_pixel_limit(self):
        with patch.object(inference, "MAX_IMAGE_PIXELS", 100):
            with self.assertRaisesRegex(InvalidImageError, "dimensions are too large"):
                inference._decode_image(image_bytes(size=(11, 10)))


if __name__ == "__main__":
    unittest.main()

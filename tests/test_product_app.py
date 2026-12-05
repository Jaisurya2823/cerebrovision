import io
import os
import unittest
from unittest.mock import patch

from PIL import Image

import app as inference_app
import deploy
from inference import InvalidImageError, ModelUnavailableError, Prediction
from deploy import limiter


def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), color=(100, 120, 140)).save(buffer, format="PNG")
    return buffer.getvalue()


class ProductAppTests(unittest.TestCase):
    def setUp(self):
        deploy.app.config.update(TESTING=True)
        deploy.app.config["RATELIMIT_ENABLED"] = False
        inference_app.app.config.update(TESTING=True)
        self.client = deploy.app.test_client()
        self.api_client = inference_app.app.test_client()

    def post_web_upload(self, content, filename="scan.png"):
        stream = io.BytesIO(content)
        try:
            return self.client.post(
                "/",
                data={"bt_image": (stream, filename)},
                content_type="multipart/form-data",
            )
        finally:
            stream.close()

    def post_api_upload(self, content, filename="scan.png"):
        stream = io.BytesIO(content)
        try:
            return self.api_client.post(
                "/predict",
                data={"file": (stream, filename)},
                content_type="multipart/form-data",
            )
        finally:
            stream.close()

    def test_home_describes_supported_scope_and_upload_limit(self):
        response = self.client.get("/")
        body = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn("cannot determine whether a tumor is present", body)
        self.assertIn("up to 8 MB", body)
        self.assertNotIn("96%+", body)
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertIn("no-store", response.headers["Cache-Control"])

    def test_missing_upload_returns_actionable_error(self):
        response = self.client.post("/", data={})

        self.assertEqual(response.status_code, 400)
        self.assertIn("Choose a PNG or JPEG", response.get_data(as_text=True))

    def test_invalid_upload_does_not_invoke_model(self):
        with patch("deploy.predict_image", side_effect=InvalidImageError("Invalid image.")) as predict:
            response = self.post_web_upload(b"bad")

        self.assertEqual(response.status_code, 400)
        self.assertIn("Invalid image.", response.get_data(as_text=True))
        predict.assert_called_once()

    def test_valid_upload_renders_result_without_saving_image(self):
        before = set(os.listdir("static/images"))
        with patch(
            "deploy.predict_image",
            return_value=Prediction(class_id=2, label="Glioma", mime_type="image/png"),
        ):
            response = self.post_web_upload(png_bytes())

        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn("Glioma", body)
        self.assertIn("data:image/png;base64,", body)
        self.assertIn("cannot determine whether a tumor is present", body)
        self.assertEqual(set(os.listdir("static/images")), before)

    def test_oversized_upload_is_rejected(self):
        oversized = b"x" * (deploy.MAX_UPLOAD_BYTES + 1)
        response = self.post_web_upload(oversized)

        self.assertEqual(response.status_code, 413)

    def test_model_failure_is_visible_as_service_unavailable(self):
        with patch("deploy.predict_image", side_effect=ModelUnavailableError("missing model")):
            with self.assertLogs("deploy", level="ERROR"):
                response = self.post_web_upload(png_bytes())

        self.assertEqual(response.status_code, 503)
        self.assertIn("temporarily unavailable", response.get_data(as_text=True))

    def test_api_requires_an_image_and_exposes_health(self):
        self.assertEqual(self.api_client.get("/healthz").status_code, 200)
        response = self.api_client.post("/predict", data={})

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_api_returns_scoped_prediction(self):
        with patch(
            "app.predict_image",
            return_value=Prediction(class_id=2, label="Glioma", mime_type="image/png"),
        ):
            response = self.post_api_upload(png_bytes())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["class_name"], "Glioma")
        self.assertIn("three tumor classes", response.get_json()["scope"])

    def test_upload_endpoint_has_a_per_ip_rate_limit(self):
        limiter.reset()
        deploy.app.config["RATELIMIT_ENABLED"] = True
        try:
            for _ in range(5):
                self.assertEqual(self.client.post("/", data={}).status_code, 400)
            response = self.client.post("/", data={})
            self.assertEqual(response.status_code, 429)
            self.assertIn("Too many uploads", response.get_data(as_text=True))
        finally:
            deploy.app.config["RATELIMIT_ENABLED"] = False
            limiter.reset()


if __name__ == "__main__":
    unittest.main()

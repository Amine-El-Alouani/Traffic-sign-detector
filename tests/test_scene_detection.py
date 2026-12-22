import unittest
from io import BytesIO

import cv2
import numpy as np

from app import app


class SceneDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        image = np.full((480, 800, 3), 210, dtype=np.uint8)
        red_points = cv2.ellipse2Poly((230, 220), (70, 70), 22, 0, 360, 45)
        cv2.fillPoly(image, [red_points], (0, 0, 230))
        cv2.circle(image, (230, 220), 49, (245, 245, 245), -1)
        cv2.circle(image, (570, 220), 65, (220, 80, 20), -1)
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("Could not encode synthetic test image")
        cls.image = encoded.tobytes()
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def post_image(self, endpoint):
        return self.client.post(
            endpoint,
            data={"image": (BytesIO(self.image), "scene.png")},
            content_type="multipart/form-data",
        )

    def test_scene_scan_proposes_multiple_regions(self):
        response = self.post_image("/api/detect")

        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertTrue(result["experimental"])
        self.assertGreaterEqual(result["count"], 2)
        for detection in result["detections"]:
            self.assertIn("name", detection)
            self.assertIn("confidence", detection)
            self.assertIn("box", detection)

    def test_single_sign_api_remains_available(self):
        response = self.post_image("/api/predict")

        self.assertEqual(response.status_code, 200)
        self.assertIn("prediction", response.get_json())


if __name__ == "__main__":
    unittest.main()

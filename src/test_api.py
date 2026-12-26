"""Exercise the API with the actual frozen predictor"""

import unittest
from fastapi.testclient import TestClient
from api import app
from predict import Predictor
from test_predict import VALID_INPUT


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()
        cls.predictor = Predictor()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_health(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertEqual(response.json()["model_id"],
                         self.predictor.model_id)

    def test_prediction_matches_direct_inference(self):
        response = self.client.post("/predict", json=VALID_INPUT)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(),
                         self.predictor.predict(VALID_INPUT))

    def test_missing_field_is_rejected(self):
        payload = dict(VALID_INPUT)
        del payload["torque_nm"]

        response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 422)

    def test_target_and_extra_fields_are_rejected(self):
        for field in ("Machine failure", "TWF", "UDI", "extra"):
            with self.subTest(field=field):
                response = self.client.post("/predict",
                                            json={**VALID_INPUT, field: 1})
                self.assertEqual(response.status_code, 422)

    def test_invalid_values_are_rejected(self):
        cases = [{"product_type": "X"},
            {"torque_nm": -1},
            {"air_temperature_k": "298.1"},
            {"rotational_speed_rpm": 1.5},
            {"rotational_speed_rpm": True},
            {"tool_wear_min": -1}]

        for replacement in cases:
            with self.subTest(replacement=replacement):
                response = self.client.post("/predict",
                                            json={**VALID_INPUT, **replacement})
                self.assertEqual(response.status_code, 422)

    def test_non_object_body_is_rejected(self):
        response = self.client.post("/predict", json=[1, 2, 3])

        self.assertEqual(response.status_code, 422)

    def test_openapi_contains_prediction_endpoint(self):
        response = self.client.get("/openapi.json")

        self.assertEqual(response.status_code, 200)
        self.assertIn("/predict", response.json()["paths"])


if __name__ == "__main__":
    unittest.main(verbosity=2)


from locust import HttpUser, task, between
from pathlib import Path

IMAGE_PATH = Path(__file__).parent / "performance_test" / "test_leaf.jpg"


class PredictionUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def predict_plant_disease(self):
        if not IMAGE_PATH.exists():
            raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

        with IMAGE_PATH.open("rb") as image:
            self.client.post(
                "/predict",
                files={
                    "file": (
                        IMAGE_PATH.name,
                        image,
                        "image/jpeg"
                    )
                },
                name="/predict"
            )

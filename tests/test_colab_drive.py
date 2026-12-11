import hashlib
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from colab_drive import sync_project_outputs


class FakeRequest:
    def __init__(self, result):
        self.result = result

    def execute(self):
        return self.result


class FakeFiles:
    def __init__(self):
        self.items = {
            "drive-root": {
                "id": "drive-root",
                "name": "Shared outputs",
                "mimeType": "application/vnd.google-apps.folder",
            }
        }
        self.content = {}
        self.next_id = 1

    def get(self, fileId, **_kwargs):
        return FakeRequest(self.items[fileId])

    def list(self, q, **_kwargs):
        if q.startswith("name = '"):
            name = q.split("name = '", 1)[1].split("'", 1)[0]
            parent_id = q.split("' in parents", 1)[0].rsplit("'", 1)[1]
        else:
            name = None
            parent_id = q.split("'", 2)[1]
        matches = [
            item.copy()
            for item in self.items.values()
            if (name is None or item.get("name") == name) and item.get("parent") == parent_id
        ]
        return FakeRequest({"files": matches})

    def create(self, body, media_body=None, **_kwargs):
        item_id = f"item-{self.next_id}"
        self.next_id += 1
        item = {
            "id": item_id,
            "name": body["name"],
            "mimeType": body.get("mimeType", "application/octet-stream"),
            "parent": body["parents"][0],
        }
        if media_body is not None:
            self.content[item_id] = Path(media_body.path).read_bytes()
            item["md5Checksum"] = hashlib.md5(self.content[item_id]).hexdigest()
        self.items[item_id] = item
        return FakeRequest({"id": item_id})

    def update(self, fileId, media_body, **_kwargs):
        item = self.items[fileId]
        self.content[fileId] = Path(media_body.path).read_bytes()
        item["md5Checksum"] = hashlib.md5(self.content[fileId]).hexdigest()
        return FakeRequest({"id": fileId})

    def get_media(self, fileId, **_kwargs):
        return FakeRequest(self.content[fileId])


class FakeService:
    def __init__(self):
        self.files_resource = FakeFiles()

    def files(self):
        return self.files_resource


class MediaFileUploadStub:
    def __init__(self, path, **_kwargs):
        self.path = path


class MediaIoBaseDownloadStub:
    def __init__(self, destination, request, **_kwargs):
        self.destination = destination
        self.request = request

    def next_chunk(self):
        self.destination.write(self.request.result)
        return None, True


class DriveSyncTests(unittest.TestCase):
    def setUp(self):
        parent = types.ModuleType("googleapiclient")
        parent.__path__ = []
        http = types.ModuleType("googleapiclient.http")
        http.MediaFileUpload = MediaFileUploadStub
        http.MediaIoBaseDownload = MediaIoBaseDownloadStub
        self.module_patch = patch.dict(
            sys.modules,
            {"googleapiclient": parent, "googleapiclient.http": http},
        )
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)

    def test_default_sync_excludes_customer_rows_and_data_directory(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "data" / "raw").mkdir(parents=True)
            (root / "data" / "raw" / "customers.parquet").write_text("private rows")
            reports = root / "trained_output" / "reports"
            reports.mkdir(parents=True)
            (reports / "metrics.json").write_text("{}")
            (reports / "eval_predictions.csv").write_text("customer_id,prompt_text")
            (reports / "confusion_matrix.csv").write_text("category,count")
            model_dir = root / "trained_output" / "colab_base_models" / "small"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text("{}")
            (model_dir / "model.safetensors").write_bytes(b"model weights")
            service = FakeService()

            sync_project_outputs(root, "drive-root", service=service)

            names = {item["name"] for item in service.files_resource.items.values()}
            self.assertIn("metrics.json", names)
            self.assertIn("confusion_matrix.csv", names)
            self.assertIn("model.safetensors", names)
            self.assertNotIn("customers.parquet", names)
            self.assertNotIn("eval_predictions.csv", names)
            remote_item_count = len(service.files_resource.items)
            sync_project_outputs(root, "drive-root", service=service)
            self.assertEqual(len(service.files_resource.items), remote_item_count)

    def test_approved_data_sync_includes_customer_rows(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "data" / "raw"
            raw_dir.mkdir(parents=True)
            (raw_dir / "customers.jsonl").write_text("{}")
            service = FakeService()

            sync_project_outputs(
                root,
                "drive-root",
                include_customer_data=True,
                service=service,
            )

            names = {item["name"] for item in service.files_resource.items.values()}
            self.assertIn("customers.jsonl", names)

    def test_restores_saved_model_files_from_drive(self):
        from colab_drive import restore_drive_folder

        with TemporaryDirectory() as temp_dir:
            service = FakeService()
            files = service.files_resource
            parent_id = "drive-root"
            for name in ("trained_output", "colab_base_models", "small"):
                item_id = f"folder-{files.next_id}"
                files.next_id += 1
                files.items[item_id] = {
                    "id": item_id,
                    "name": name,
                    "mimeType": "application/vnd.google-apps.folder",
                    "parent": parent_id,
                }
                parent_id = item_id
            model_bytes = b"weights"
            files.items["model-config"] = {
                "id": "model-config",
                "name": "config.json",
                "mimeType": "application/json",
                "parent": parent_id,
                "md5Checksum": hashlib.md5(b"{}").hexdigest(),
            }
            files.content["model-config"] = b"{}"
            files.items["model-weights"] = {
                "id": "model-weights",
                "name": "model.safetensors",
                "mimeType": "application/octet-stream",
                "parent": parent_id,
                "md5Checksum": hashlib.md5(model_bytes).hexdigest(),
            }
            files.content["model-weights"] = model_bytes

            restored = restore_drive_folder(
                Path(temp_dir),
                "drive-root",
                Path("trained_output/colab_base_models/small"),
                service=service,
            )

            model_path = Path(temp_dir) / "trained_output" / "colab_base_models" / "small"
            self.assertTrue(restored)
            self.assertEqual((model_path / "config.json").read_bytes(), b"{}")
            self.assertEqual((model_path / "model.safetensors").read_bytes(), model_bytes)


if __name__ == "__main__":
    unittest.main()

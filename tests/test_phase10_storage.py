import tempfile
import types
import unittest
from unittest.mock import patch

from services.storage import LocalPrivateStorage, AzureBlobStorage, storage_from_config


class PhaseTenStorageTests(unittest.TestCase):
    def test_local_storage_put_read_delete_and_traversal_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            storage = LocalPrivateStorage(directory)
            key = storage.put("speech_cache/example.mp3", b"mp3")
            self.assertEqual(storage.get(key), b"mp3")
            storage.delete(key)
            with self.assertRaises(FileNotFoundError):
                storage.read(key)
            with self.assertRaises(ValueError):
                storage.put("../outside.txt", b"x")

    def test_storage_factory_selects_local_by_default_and_mocked_azure(self):
        with tempfile.TemporaryDirectory() as directory:
            storage = storage_from_config({"STORAGE_BACKEND": "local", "PRIVATE_UPLOAD_DIR": directory})
            self.assertIsInstance(storage, LocalPrivateStorage)

        uploaded = {}

        class FakeContainer:
            def upload_blob(self, name, data, overwrite=False):
                uploaded[name] = bytes(data)

            def download_blob(self, name):
                if name not in uploaded:
                    exc = RuntimeError("missing")
                    exc.status_code = 404
                    raise exc
                return types.SimpleNamespace(readall=lambda: uploaded[name])

            def delete_blob(self, name):
                uploaded.pop(name, None)

        class FakeBlobServiceClient:
            def __init__(self, account_url, credential):
                self.account_url = account_url
                self.credential = credential

            def get_container_client(self, name):
                self.container_name = name
                return FakeContainer()

        fake_container_client = FakeBlobServiceClient
        fake_identity = types.SimpleNamespace(DefaultAzureCredential=lambda: object())
        fake_blob = types.SimpleNamespace(BlobServiceClient=fake_container_client)

        fake_identity_module = types.ModuleType("azure.identity")
        fake_identity_module.DefaultAzureCredential = fake_identity.DefaultAzureCredential
        fake_blob_module = types.ModuleType("azure.storage.blob")
        fake_blob_module.BlobServiceClient = fake_blob.BlobServiceClient
        azure_module = types.ModuleType("azure")
        azure_module.__path__ = []
        storage_module = types.ModuleType("azure.storage")
        storage_module.__path__ = []

        with patch.dict(__import__("sys").modules, {
            "azure": azure_module,
            "azure.identity": fake_identity_module,
            "azure.storage": storage_module,
            "azure.storage.blob": fake_blob_module,
        }):
            storage = AzureBlobStorage("https://example.invalid", "private")
            storage._container = FakeContainer()
            key = storage.put("resumes/example.pdf", b"%PDF")
            self.assertEqual(key, "resumes/example.pdf")
            self.assertEqual(storage.get(key), b"%PDF")
            storage.delete(key)
            with self.assertRaises(FileNotFoundError):
                storage.get(key)


if __name__ == "__main__":
    unittest.main()

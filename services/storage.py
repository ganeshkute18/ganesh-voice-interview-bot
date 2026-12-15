import os
import posixpath
import uuid
from pathlib import Path

from werkzeug.utils import secure_filename


class LocalPrivateStorage:
    """Local private storage; files are not served by Flask's static route."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        relative = posixpath.normpath(str(key).replace("\\", "/")).lstrip("/")
        if relative in ("", ".", "..") or relative.startswith("../"):
            raise ValueError("Invalid storage key")
        path = (self.root / relative).resolve()
        if self.root not in path.parents:
            raise ValueError("Invalid storage key")
        return path

    def save(self, filename, content):
        suffix = Path(secure_filename(filename)).suffix.lower()
        key = f"{uuid.uuid4().hex}{suffix}"
        return self.put(key, content)

    def put(self, key, content):
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return posixpath.normpath(str(key).replace("\\", "/")).lstrip("/")

    def read(self, key):
        path = self._path(key)
        if not path.is_file():
            raise FileNotFoundError(key)
        return path.read_bytes()

    def get(self, key):
        return self.read(key)

    def delete(self, key):
        path = self._path(key)
        if path.is_file():
            path.unlink()


class AzureBlobStorage:
    """Private Azure Blob storage using Azure managed identity credentials."""

    def __init__(self, account_url, container_name):
        try:
            from azure.identity import DefaultAzureCredential
            from azure.storage.blob import BlobServiceClient
        except ImportError as exc:
            raise RuntimeError("Azure Blob dependencies are not installed.") from exc
        if not account_url or not container_name:
            raise RuntimeError("Azure storage account URL and container name are required.")
        credential = DefaultAzureCredential()
        self._client = BlobServiceClient(account_url=account_url, credential=credential)
        self._container = self._client.get_container_client(container_name)

    @staticmethod
    def _safe_key(key):
        relative = posixpath.normpath(str(key).replace("\\", "/")).lstrip("/")
        if relative in ("", ".", "..") or relative.startswith("../"):
            raise ValueError("Invalid storage key")
        return relative

    def save(self, filename, content):
        suffix = Path(secure_filename(filename)).suffix.lower()
        key = f"{uuid.uuid4().hex}{suffix}"
        return self.put(key, content)

    def put(self, key, content):
        key = self._safe_key(key)
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError("Blob content must be bytes")
        self._container.upload_blob(name=key, data=bytes(content), overwrite=True)
        return key

    def read(self, key):
        key = self._safe_key(key)
        try:
            return self._container.download_blob(key).readall()
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                raise FileNotFoundError(key) from exc
            raise

    def get(self, key):
        return self.read(key)

    def delete(self, key):
        key = self._safe_key(key)
        try:
            self._container.delete_blob(key)
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404:
                raise


def storage_from_config(config):
    if str(config.get("STORAGE_BACKEND", "local")).lower() == "azure":
        return AzureBlobStorage(
            config.get("AZURE_STORAGE_ACCOUNT_URL"),
            config.get("AZURE_STORAGE_CONTAINER"),
        )
    return LocalPrivateStorage(config.get("PRIVATE_UPLOAD_DIR") or os.path.join("instance", "private_uploads"))

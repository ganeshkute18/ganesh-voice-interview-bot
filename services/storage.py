import os
import uuid
from pathlib import Path

from werkzeug.utils import secure_filename


class LocalPrivateStorage:
    """Local private storage; files are not served by Flask's static route."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, filename, content):
        suffix = Path(secure_filename(filename)).suffix.lower()
        key = f"{uuid.uuid4().hex}{suffix}"
        destination = (self.root / key).resolve()
        if destination.parent != self.root:
            raise ValueError("Invalid storage key")
        destination.write_bytes(content)
        return key

    def read(self, key):
        path = (self.root / key).resolve()
        if path.parent != self.root or not path.is_file():
            raise FileNotFoundError(key)
        return path.read_bytes()

    def delete(self, key):
        path = (self.root / key).resolve()
        if path.parent == self.root and path.is_file():
            path.unlink()


def storage_from_config(config):
    return LocalPrivateStorage(config.get("PRIVATE_UPLOAD_DIR") or os.path.join("instance", "private_uploads"))

"""Write experiment reports atomically and identify checkpoint files."""

import hashlib
import json


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    temp.replace(path)

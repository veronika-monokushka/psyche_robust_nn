"""Atomic artifacts and checksums, including resumable-stage validation."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        writer(Path(tmp))
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda p: p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n"))


def read_json(path):
    return json.loads(Path(path).read_text())


def write_frame(path, frame):
    atomic_write(path, lambda p: frame.to_parquet(p, index=True))


def complete_artifacts(path, names):
    return {name: sha256(Path(path)/name) for name in names}


def completed(path):
    path = Path(path)
    try:
        status = read_json(path/"status.json")
        if status["status"] != "complete" or not status.get("artifacts"):
            return False
        return all((path/name).is_file() and sha256(path/name) == checksum
                   for name, checksum in status["artifacts"].items())
    except (OSError, ValueError, KeyError):
        return False

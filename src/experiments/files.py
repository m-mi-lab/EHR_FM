"""Result files are written under a temporary name and then renamed, so a killed run never leaves a
partial file that the next run would take for finished work."""

import json
import os
from pathlib import Path

import numpy as np


def write_then_rename(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(temporary, "wb") as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_npz(path, compressed=False, **arrays):
    save = np.savez_compressed if compressed else np.savez
    write_then_rename(path, lambda handle: save(handle, **arrays))


def write_json(path, content):
    text = json.dumps(content, indent=1) + "\n"
    write_then_rename(path, lambda handle: handle.write(text.encode()))

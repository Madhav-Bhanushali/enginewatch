"""Verified NASA archive download and strict engine-history parsing."""

import hashlib
import io
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

NASA = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
ZENODO = "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1"
ARCHIVE_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
SHA256 = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}


def verify(content: bytes, digest: str) -> None:
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("SHA-256 mismatch, expected " + digest)


def fetch(folder: Path, archive: Path | None = None) -> str:
    """Extract only the three expected, verified members. Also accept an offline ZIP."""
    if archive is not None:
        source = str(archive)
        content = archive.read_bytes()
        verify(content, ARCHIVE_SHA256)
    else:
        errors = []
        for source in (NASA, ZENODO):
            try:
                with urlopen(source, timeout=60) as response:
                    content = response.read(13_000_000)
                verify(content, ARCHIVE_SHA256)
                break
            except (URLError, OSError, ValueError) as exc:
                errors.append(f"{source}: {exc}")
        else:
            raise RuntimeError("Could not fetch verified C-MAPSS archive\n" + "\n".join(errors))
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        files = {name: z.read(name) for name in SHA256}
    for name, blob in files.items():
        verify(blob, SHA256[name])
    folder.mkdir(parents=True, exist_ok=True)
    for name, blob in files.items():
        (folder / name).write_bytes(blob)
    return source


def read_fd001(folder: Path, split: str) -> np.ndarray:
    name = f"{split}_FD001.txt"
    content = (folder / name).read_bytes()
    verify(content, SHA256[name])
    return np.loadtxt(io.BytesIO(content))


def histories(rows: np.ndarray) -> dict[int, np.ndarray]:
    """Separate ordered histories. Reject missing cycles or ambiguous engine IDs."""
    if rows.ndim != 2 or rows.shape[1] != 26 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError("expected finite data in 26 columns")
    ids = rows[:, 0]
    if np.any(ids < 1) or np.any(ids != np.floor(ids)) or np.any(np.diff(ids) < 0):
        raise ValueError("engine IDs must be positive integers in ascending order")
    groups = np.split(rows, np.flatnonzero(np.diff(ids)) + 1)
    for group in groups:
        if not np.array_equal(group[:, 1], np.arange(1, len(group) + 1)):
            raise ValueError(f"engine {group[0, 0]:g} must have contiguous cycles starting at 1")
    return {int(group[0, 0]): group for group in groups}

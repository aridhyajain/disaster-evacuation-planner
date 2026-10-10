"""Check that every Python file has a non-empty companion .txt documentation file."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SKIPPED_DIRS = frozenset({"venv", ".git", "__pycache__", "outputs", ".pytest_cache"})
REQUIRED_HEADINGS = ("PURPOSE", "CHANGELOG")


def find_python_files(root: Path) -> list[Path]:
    """Return every .py file under root that needs a doc, skipping ignored folders.

    Empty `__init__.py` files (zero bytes or whitespace only) are excluded.
    """
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS)
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            path = Path(dirpath) / filename
            if filename == "__init__.py" and not path.read_text(encoding="utf-8").strip():
                continue
            found.append(path)
    return found


def doc_problems(py_file: Path) -> list[str]:
    """Return the problems with py_file's companion .txt file (empty list if fine)."""
    txt_file = py_file.with_suffix(".txt")
    if not txt_file.is_file():
        return ["missing .txt file"]
    text = txt_file.read_text(encoding="utf-8")
    if not text.strip():
        return ["empty .txt file"]
    return [f"missing heading {h!r}" for h in REQUIRED_HEADINGS if h not in text]


def test_every_python_file_has_documentation() -> None:
    """Every .py file has a same-named .txt with PURPOSE and CHANGELOG headings."""
    failures: list[str] = []
    for py_file in find_python_files(REPO_ROOT):
        for problem in doc_problems(py_file):
            failures.append(f"{py_file.relative_to(REPO_ROOT).as_posix()}: {problem}")
    assert not failures, "Documentation problems:\n" + "\n".join(failures)

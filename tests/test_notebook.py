"""The Kaggle notebook embeds the repo's modules unchanged, and every code cell is valid Python."""
from __future__ import annotations

import ast

import nbformat

from halfturn import notebook
from halfturn.utils import REPO_ROOT

NB = nbformat.read(notebook.NOTEBOOK, as_version=4)


def _code_cells():
    return [c.source for c in NB.cells if c.cell_type == "code"]


def test_notebook_matches_a_fresh_build():
    fresh = [(c.cell_type, c.source) for c in notebook.build().cells]
    assert fresh == [(c.cell_type, c.source) for c in NB.cells], "run: python -m halfturn.notebook"


def test_embedded_modules_are_identical():
    for name in notebook.EMBEDDED:
        header = f"%%writefile /tmp/halfturn/code/halfturn/{name}\n"
        cell = next(c for c in _code_cells() if c.startswith(header))
        assert cell[len(header):] == (REPO_ROOT / "halfturn" / name).read_text().strip()


def test_code_cells_parse():
    for src in _code_cells():
        body = src.split("\n", 1)[1] if src.startswith("%%writefile") else src
        ast.parse(body)


def test_downloads_only_the_test_split():
    text = "\n".join(_code_cells())
    assert 'filename="test.zip"' in text
    for other in ("train.zip", "valid.zip", "challenge.zip", "snapshot_download"):
        assert other not in text

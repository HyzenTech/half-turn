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


def test_phase1_notebook_embeds_its_modules_and_downloads_only_test():
    from halfturn import notebook_phase1 as p1
    nb = nbformat.read(p1.NOTEBOOK, as_version=4)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    for name in p1.EMBEDDED:
        header = f"%%writefile /tmp/halfturn/code/halfturn/{name}\n"
        cell = next(c for c in code if c.startswith(header))
        assert cell[len(header):] == (REPO_ROOT / "halfturn" / name).read_text().strip(), \
            "run: python -m halfturn.notebook_phase1"
    for src in code:
        if src.startswith("%%writefile"):
            if src.split("\n", 1)[0].endswith(".py"):
                ast.parse(src.split("\n", 1)[1])
        else:
            ast.parse(src)
    text = "\n".join(code)
    assert 'filename="test.zip"' in text and "train.zip" not in text and "valid.zip" not in text
    assert all(not o.outputs for o in nb.cells if o.cell_type == "code")


def test_v11_notebook_embeds_its_modules_and_downloads_only_test_and_validation():
    from halfturn import notebook_v11 as nb11
    nb = nbformat.read(nb11.NOTEBOOK, as_version=4)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    for name in nb11.EMBEDDED:
        header = f"%%writefile /tmp/halfturn/code/halfturn/{name}\n"
        cell = next(c for c in code if c.startswith(header))
        assert cell[len(header):] == (REPO_ROOT / "halfturn" / name).read_text().strip(), "run: python -m halfturn.v11 notebook"
    for src in code:
        if src.startswith("%%writefile"):
            if src.split("\n", 1)[0].endswith(".py"):
                ast.parse(src.split("\n", 1)[1])
        else:
            ast.parse(src)
    text = "\n".join(code)
    assert "'test.zip'" in text and "'valid.zip'" in text
    assert "train.zip" not in text and "challenge.zip" not in text and "snapshot_download" not in text
    assert "--after 25" in text and "--before 38" in text
    assert "ffmpeg" not in text                      # no review videos (no frames saved)
    assert all(not o.outputs for o in nb.cells if o.cell_type == "code")

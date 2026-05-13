import json
from pathlib import Path


def test_notebooks_are_valid_json() -> None:
    project_root = Path(__file__).resolve().parents[1]
    notebooks = sorted((project_root / "notebooks").glob("*.ipynb"))

    assert len(notebooks) == 6
    for notebook in notebooks:
        payload = json.loads(notebook.read_text(encoding="utf-8"))
        assert payload["nbformat"] == 4
        assert payload["cells"]

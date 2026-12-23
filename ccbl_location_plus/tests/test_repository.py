"""The published folder is complete and holds nothing private."""
import json
import re
import unittest
from pathlib import Path
from urllib.parse import unquote

from .support import NOTEBOOK

FOLDER = Path(__file__).resolve().parents[1]


class Repository(unittest.TestCase):
    def test_links_resolve(self):
        for doc in [FOLDER.parent / "README.md", *FOLDER.rglob("*.md")]:
            for link in re.findall(r"\]\(([^)#]+)\)", doc.read_text(encoding="utf-8")):
                if not link.startswith("http") and (doc.parent != FOLDER.parent or FOLDER.name in link):
                    self.assertTrue((doc.parent / unquote(link)).exists(), f"{doc.name}: {link}")

    def test_original_notebook_has_no_saved_output(self):
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        self.assertFalse([i for i, c in enumerate(cells) if c.get("outputs")])

    def test_only_reviewed_file_types(self):
        images = {"calibration.png", "reliability_curves.png", "command_metric_comparison.png", "location_heatmaps.png", "sample_pitcher_report.png"}
        for f in FOLDER.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts:
                self.assertTrue(f.name in images or f.suffix in {".py", ".md", ".txt"} or f == NOTEBOOK, f.name)


if __name__ == "__main__":
    unittest.main()

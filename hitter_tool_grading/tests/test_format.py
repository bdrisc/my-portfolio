import ast
import io
import json
import tokenize
import unittest
from pathlib import Path

class ProjectFormatTests(unittest.TestCase):
    def test_code_only_project(self):
        package=Path(__file__).resolve().parents[1]
        notebook=json.loads((package.parent/"Grading_Statcast.ipynb").read_text(encoding="utf-8"))
        self.assertTrue(all(c["cell_type"]=="code" for c in notebook["cells"]))
        sources=[(str(path),path.read_text(encoding="utf-8")) for path in package.rglob("*.py")]
        sources.extend((f"notebook cell {i}","".join(cell["source"])) for i,cell in enumerate(notebook["cells"]))
        for label,source in sources:
            with self.subTest(source=label):
                self.assertFalse(any(t.type==tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(source).readline)))
                self.assertFalse(any(ast.get_docstring(n) is not None for n in ast.walk(ast.parse(source)) if isinstance(n,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))))

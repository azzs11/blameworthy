"""Scripts do their work in main(), behind a __main__ guard: importing one (as
multiprocessing's spawn does) must not run it."""

import ast
from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).resolve().parents[1] / "scripts").glob("*.py"))
ALLOWED = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)


def _is_guard(node):
    return isinstance(node, ast.If) and "__main__" in ast.unparse(node.test)


def _is_constant(node):  # NAME = literal, e.g. SEEDS = (1, 2)
    if not isinstance(node, ast.Assign | ast.AnnAssign):
        return False
    try:
        ast.literal_eval(node.value)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("path", SCRIPTS, ids=[p.name for p in SCRIPTS])
def test_script_has_no_module_level_work(path):
    tree = ast.parse(path.read_text())
    body = tree.body
    assert ast.get_docstring(tree), "missing docstring with usage"
    for node in body[1:]:
        assert isinstance(node, ALLOWED) or _is_guard(node) or _is_constant(node), (
            f"line {node.lineno}: module-level {type(node).__name__}"
        )
    assert any(_is_guard(n) for n in body), "no __main__ guard"

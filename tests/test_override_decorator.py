"""Require ``@override`` on methods that replace a parent or protocol member."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "newrl"
TREES = (SRC, ROOT / "tests")

EXEMPT = frozenset(
    {"__init__", "__new__", "__init_subclass__", "__post_init__"}
)

LIBRARY_METHODS: dict[str, frozenset[str]] = {
    "Module": frozenset(
        {
            "forward",
            "_load_from_state_dict",
            "extra_repr",
            "state_dict",
            "load_state_dict",
            "train",
            "eval",
        }
    ),
    "Optimizer": frozenset({"step", "zero_grad", "state_dict", "load_state_dict"}),
    "Transform": frozenset({"transform"}),
    "ViewerNull": frozenset(
        {"log_mesh", "log_instances", "log_state", "begin_frame", "end_frame", "close"}
    ),
    "StringIO": frozenset({"isatty", "write", "flush", "getvalue"}),
}


def _has_override(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        ast.unparse(deco) == "override" or ast.unparse(deco).endswith(".override")
        for deco in fn.decorator_list
    )


def _class_defs(tree: ast.AST, mod: str) -> dict[str, dict]:
    classes: dict[str, dict] = {}

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            qual = ".".join([mod, *self.stack, node.name])
            methods: dict[str, bool] = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[item.name] = _has_override(item)
            classes[qual] = {
                "name": node.name,
                "mod": mod,
                "bases": [ast.unparse(base) for base in node.bases],
                "methods": methods,
            }
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

    Visitor().visit(tree)
    return classes


def _module_name(path: Path) -> str:
    if SRC in path.parents or path.parent == SRC:
        return ".".join(path.relative_to(SRC.parent).with_suffix("").parts)
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


def load_classes() -> dict[str, dict]:
    classes: dict[str, dict] = {}
    for root in TREES:
        for path in root.rglob("*.py"):
            classes.update(_class_defs(ast.parse(path.read_text()), _module_name(path)))
    return classes


def _resolve_base(qual: str, base: str, classes: dict[str, dict]) -> str | None:
    short = base.split(".")[-1]
    by_short: dict[str, list[str]] = {}
    for name, info in classes.items():
        by_short.setdefault(info["name"], []).append(name)
    prefix = qual.rsplit(".", 1)[0]
    same = [name for name in by_short.get(short, []) if name.startswith(prefix)]
    if len(same) == 1:
        return same[0]
    hits = by_short.get(short, [])
    if len(hits) == 1:
        return hits[0]
    return None


def _library_methods(base: str) -> frozenset[str]:
    short = base.split(".")[-1]
    if short == "Module" or base.endswith("nn.Module"):
        return LIBRARY_METHODS["Module"]
    return LIBRARY_METHODS.get(short, frozenset())


def ancestor_methods(
    qual: str, classes: dict[str, dict], seen: set[str] | None = None
) -> dict[str, bool]:
    if seen is None:
        seen = set()
    if qual in seen:
        return {}
    seen.add(qual)
    info = classes[qual]
    methods = dict(info["methods"])
    for base in info["bases"]:
        parent = _resolve_base(qual, base, classes)
        if parent is not None:
            for name, marked in ancestor_methods(parent, classes, seen).items():
                methods.setdefault(name, marked)
        else:
            for name in _library_methods(base):
                methods.setdefault(name, True)
    return methods


def missing_overrides(classes: dict[str, dict] | None = None) -> list[str]:
    classes = load_classes() if classes is None else classes
    missing: list[str] = []
    for qual, info in classes.items():
        if not info["bases"]:
            continue
        inherited: dict[str, bool] = {}
        for base in info["bases"]:
            parent = _resolve_base(qual, base, classes)
            if parent is not None:
                inherited.update(ancestor_methods(parent, classes))
            else:
                for name in _library_methods(base):
                    inherited[name] = True
        for name, marked in info["methods"].items():
            if name in EXEMPT or name not in inherited or marked:
                continue
            missing.append(f"{qual}.{name}")
    return sorted(missing)


class OverrideDecoratorTests(unittest.TestCase):
    def test_overrides_are_marked(self) -> None:
        missing = missing_overrides()
        self.assertEqual(
            missing,
            [],
            "Mark each overriding method with @override:\n" + "\n".join(missing),
        )


if __name__ == "__main__":
    unittest.main()

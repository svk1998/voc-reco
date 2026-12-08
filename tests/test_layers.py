"""Enforce the package layers: app -> online / offline / evaluation -> core -> clients -> config.

A module may import from its own layer and the layers below it, never from above.
online and offline are siblings: online (the live service) must not import offline (the batch pipeline).
"""
import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "voc_reco"
RANK = {"config": 0, "clients": 1, "core": 2, "online": 3, "offline": 3, "evaluation": 4, "app": 5}
ALLOWED_SIBLINGS = {("offline", "online"), ("evaluation", "online"), ("evaluation", "offline")}


def layer_of(module):
    parts = module.split(".")
    if parts[0] != "voc_reco" or len(parts) < 2:
        return None
    return parts[1] if parts[1] in RANK else None


def imports(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "voc_reco":                   # from voc_reco import config / app ...
                yield from (f"voc_reco.{a.name}" for a in node.names)
            else:
                yield node.module
        elif isinstance(node, ast.Import):
            yield from (a.name for a in node.names)


MODULES = [p for p in PACKAGE.rglob("*.py") if p.parent != PACKAGE or p.stem == "config"]


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(PACKAGE)))
def test_imports_only_point_down(path):
    own = "config" if path.stem == "config" and path.parent == PACKAGE else path.parent.name
    bad = []
    for module in imports(path):
        target = layer_of(module)
        if target is None or target == own:
            continue
        if RANK[target] > RANK[own] or (RANK[target] == RANK[own] and (own, target) not in ALLOWED_SIBLINGS):
            bad.append(module)
    assert not bad, f"{own} layer must not import {bad}"


def test_every_module_belongs_to_a_layer():
    stray = [p.name for p in PACKAGE.glob("*.py") if p.stem not in {"__init__", "__main__", "config"}]
    assert not stray, f"put {stray} in one of {sorted(RANK)}"

"""Pluggable embroidery-engine interface. The editor talks to `EmbroideryEngine`, so a real engine
(Ink/Stitch library, a Wilcom SDK, a commercial service...) can replace the built-in generators later."""
from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from typing import List

from . import compile as comp
from . import export as exp


class EmbroideryEngine(ABC):
    name = "abstract"

    @abstractmethod
    def available(self) -> dict: ...
    @abstractmethod
    def generate(self, obj: dict) -> dict: ...
    @abstractmethod
    def export(self, design: dict, fmt: str) -> bytes: ...


class BuiltinEngine(EmbroideryEngine):
    name = "builtin"

    def available(self):
        return {"name": self.name, "available": True, "stitchTypes": ["running", "triple", "satin", "tatami", "fishbone", "radial", "zigzag", "motif", "manual", "applique"],
                "notes": "Built-in generators (turning/split satin, band-network satin with branching, radial satin, fishbone, tatami with edge travel + pull comp, run, triple, motif, manual, applique; 7 underlay types; tie-in/off) + pyembroidery writers. Rule-based; not validated on a physical machine."}

    def generate(self, obj):
        return comp.get_stitches(obj)

    def export(self, design, fmt):
        return exp.export_machine(design, fmt)


class InkStitchEngine(EmbroideryEngine):
    """Integration point only. Ink/Stitch is a GPL Inkscape extension that consumes SVG with
    'inkstitch:' parameters (this app's SVG export already writes fill params). Calling it as an
    engine is NOT implemented in this MVP."""
    name = "inkstitch"

    def available(self):
        found = shutil.which("inkstitch") or shutil.which("inkscape")
        return {"name": self.name, "available": False, "detected": bool(found),
                "notes": "Not implemented. Ink/Stitch (GPL) would be driven through its SVG parameters; kept as a documented extension point."}

    def generate(self, obj):
        raise NotImplementedError("Ink/Stitch engine is not implemented in this MVP")

    def export(self, design, fmt):
        raise NotImplementedError


ENGINES: List[EmbroideryEngine] = [BuiltinEngine(), InkStitchEngine()]

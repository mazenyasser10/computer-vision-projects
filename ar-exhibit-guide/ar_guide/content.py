"""Exhibit content: which overlay each marker triggers (stretch goal).

The catalog is a JSON file so curators can edit content without touching
code. Keys are ArUco ids (as strings) or image-target names.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Exhibit:
    key: str
    title: str
    subtitle: str = ""
    body: str = ""
    accent: tuple[int, int, int] = (0, 140, 255)  # BGR
    link: str = ""
    marker_length_m: float | None = None  # overrides catalog default
    extra: dict = field(default_factory=dict)


@dataclass
class ImageTargetSpec:
    name: str
    image: str           # path relative to the catalog file
    width_m: float       # printed width of the image


class ExhibitCatalog:
    def __init__(self, dictionary: str, marker_length_m: float,
                 exhibits: dict[str, Exhibit], image_targets: list[ImageTargetSpec] | None = None,
                 base_dir: Path | None = None):
        self.dictionary = dictionary
        self.marker_length_m = marker_length_m
        self.exhibits = exhibits
        self.image_targets = image_targets or []
        self.base_dir = base_dir or Path(".")

    @classmethod
    def load(cls, path: str | Path) -> "ExhibitCatalog":
        path = Path(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        exhibits = {}
        for key, e in d.get("exhibits", {}).items():
            e = dict(e)
            accent = tuple(e.pop("accent_bgr", (0, 140, 255)))
            known = {k: e.pop(k) for k in ("title", "subtitle", "body", "link", "marker_length_m") if k in e}
            exhibits[str(key)] = Exhibit(key=str(key), accent=accent, extra=e, **known)
        targets = [ImageTargetSpec(**t) for t in d.get("image_targets", [])]
        return cls(d.get("dictionary", "DICT_5X5_100"), float(d.get("marker_length_m", 0.10)),
                   exhibits, targets, path.parent)

    def get(self, key) -> Exhibit:
        key = str(key)
        if key in self.exhibits:
            return self.exhibits[key]
        # Unknown marker: still show something so you can see detection works.
        return Exhibit(key=key, title=f"Marker {key}", subtitle="No exhibit registered",
                       body="Add this id to exhibits.json to attach content.", accent=(128, 128, 128))

    def marker_length(self, key) -> float:
        e = self.exhibits.get(str(key))
        return e.marker_length_m if e and e.marker_length_m else self.marker_length_m

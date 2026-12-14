"""Reader/writer for the "CVAT for images 1.1" XML annotation format.

Label scheme (see LABELING.md):
  * two polygons per visible gate: `gate_outer` and `gate_inner`
  * attribute `gate_id` in {1,2,3,4}
  * the training target is (union of outer) minus (union of inner), i.e. the
    gate frame only.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone

import cv2
import numpy as np

LABEL_OUTER = "gate_outer"
LABEL_INNER = "gate_inner"
GATE_IDS = (1, 2, 3, 4)


@dataclass
class Polygon:
    label: str
    gate_id: int
    points: np.ndarray  # Nx2 float, pixel coords in the ORIGINAL image size
    occluded: bool = False

    @property
    def is_quad(self) -> bool:
        return len(self.points) == 4


@dataclass
class ImageAnnotation:
    name: str
    width: int
    height: int
    polygons: list[Polygon] = field(default_factory=list)
    frame_id: int = 0

    def of(self, label: str, gate_id: int | None = None) -> list[Polygon]:
        return [p for p in self.polygons
                if p.label == label and (gate_id is None or p.gate_id == gate_id)]

    @property
    def gate_ids(self) -> list[int]:
        return sorted({p.gate_id for p in self.polygons})


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def _parse_points(s: str) -> np.ndarray:
    pts = [tuple(float(v) for v in chunk.split(",")) for chunk in s.strip().split(";") if chunk]
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


def parse_cvat_xml(path: str) -> list[ImageAnnotation]:
    root = ET.parse(path).getroot()
    out: list[ImageAnnotation] = []
    for img in root.findall("image"):
        ann = ImageAnnotation(name=img.get("name", ""),
                              width=int(img.get("width", 0)),
                              height=int(img.get("height", 0)),
                              frame_id=int(img.get("id", 0)))
        for poly in img.findall("polygon"):
            label = poly.get("label", "")
            if label not in (LABEL_OUTER, LABEL_INNER):
                continue
            gate_id = 0
            for attr in poly.findall("attribute"):
                if attr.get("name") == "gate_id":
                    try:
                        gate_id = int(float((attr.text or "0").strip()))
                    except ValueError:
                        gate_id = 0
            ann.polygons.append(Polygon(label=label, gate_id=gate_id,
                                        points=_parse_points(poly.get("points", "")),
                                        occluded=poly.get("occluded", "0") == "1"))
        out.append(ann)
    return out


# --------------------------------------------------------------------------- #
# rasterisation
# --------------------------------------------------------------------------- #
def rasterise_mask(ann: ImageAnnotation, out_size: tuple[int, int] | None = None,
                   supersample: int = 2, gate_ids: list[int] | None = None) -> np.ndarray:
    """Border mask as float32 in [0, 1], shape (H, W).

    out_size is (width, height); defaults to the annotation's own size.
    Polygons are filled at `supersample`x resolution and area-averaged down so
    that the 15 cm border survives as a soft edge instead of aliasing away.
    """
    ow, oh = out_size if out_size else (ann.width, ann.height)
    ss = max(1, int(supersample))
    w, h = ow * ss, oh * ss
    sx, sy = w / ann.width, h / ann.height

    def fill(label: str) -> np.ndarray:
        canvas = np.zeros((h, w), dtype=np.uint8)
        polys = []
        for p in ann.polygons:
            if p.label != label or len(p.points) < 3:
                continue
            if gate_ids is not None and p.gate_id not in gate_ids:
                continue
            q = p.points * np.array([sx, sy])
            polys.append(np.round(q).astype(np.int32))
        if polys:
            cv2.fillPoly(canvas, polys, 1)
        return canvas

    border = (fill(LABEL_OUTER) & (1 - fill(LABEL_INNER))).astype(np.float32)
    if ss > 1:
        border = border.reshape(oh, ss, ow, ss).mean(axis=(1, 3))
    return border.astype(np.float32)


def rasterise_inner(ann: ImageAnnotation, out_size: tuple[int, int] | None = None
                    ) -> np.ndarray:
    """Union of the inner polygons (the holes), uint8 {0,1}. Used for debug only."""
    ow, oh = out_size if out_size else (ann.width, ann.height)
    canvas = np.zeros((oh, ow), dtype=np.uint8)
    sx, sy = ow / ann.width, oh / ann.height
    polys = [np.round(p.points * np.array([sx, sy])).astype(np.int32)
             for p in ann.polygons if p.label == LABEL_INNER and len(p.points) >= 3]
    if polys:
        cv2.fillPoly(canvas, polys, 1)
    return canvas


def corners_from_annotation(ann: ImageAnnotation, label: str = LABEL_INNER
                            ) -> dict[int, np.ndarray]:
    """gate_id -> 4x2 corners, for polygons labelled with exactly 4 vertices.

    Polygons with more vertices are assumed to be curvature-following outlines
    of a clipped or near gate, for which the 4 true corners are not recoverable
    from the polygon alone, so they are skipped.
    """
    from .geometry import sort_corners_image
    out: dict[int, np.ndarray] = {}
    for p in ann.of(label):
        if p.is_quad:
            out[p.gate_id] = sort_corners_image(p.points)
    return out


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def _labels_meta() -> ET.Element:
    labels = ET.Element("labels")
    for name, colour in ((LABEL_OUTER, "#ff007f"), (LABEL_INNER, "#00ffcc")):
        lab = ET.SubElement(labels, "label")
        ET.SubElement(lab, "name").text = name
        ET.SubElement(lab, "color").text = colour
        ET.SubElement(lab, "type").text = "polygon"
        attrs = ET.SubElement(lab, "attributes")
        attr = ET.SubElement(attrs, "attribute")
        ET.SubElement(attr, "name").text = "gate_id"
        ET.SubElement(attr, "mutable").text = "False"
        ET.SubElement(attr, "input_type").text = "select"
        ET.SubElement(attr, "default_value").text = "1"
        ET.SubElement(attr, "values").text = "\n".join(str(i) for i in GATE_IDS)
    return labels


def write_cvat_xml(path: str, images: list[ImageAnnotation], task_name: str = "gatenet") -> None:
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f+00:00")
    ET.SubElement(task, "id").text = "1"
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(images))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker")
    ET.SubElement(task, "created").text = now
    ET.SubElement(task, "updated").text = now
    ET.SubElement(task, "subset").text = "default"
    ET.SubElement(task, "start_frame").text = "0"
    ET.SubElement(task, "stop_frame").text = str(max(0, len(images) - 1))
    ET.SubElement(task, "frame_filter")
    task.append(_labels_meta())
    segments = ET.SubElement(task, "segments")
    seg = ET.SubElement(segments, "segment")
    ET.SubElement(seg, "id").text = "1"
    ET.SubElement(seg, "start").text = "0"
    ET.SubElement(seg, "stop").text = str(max(0, len(images) - 1))
    ET.SubElement(meta, "dumped").text = now

    for i, ann in enumerate(images):
        el = ET.SubElement(root, "image", id=str(i), name=ann.name,
                           width=str(ann.width), height=str(ann.height))
        for p in ann.polygons:
            pstr = ";".join(f"{x:.2f},{y:.2f}" for x, y in p.points)
            pel = ET.SubElement(el, "polygon", label=p.label, source="manual",
                                occluded="1" if p.occluded else "0",
                                points=pstr, z_order="0")
            a = ET.SubElement(pel, "attribute", name="gate_id")
            a.text = str(p.gate_id)

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

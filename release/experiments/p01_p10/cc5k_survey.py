"""Survey of the CubiCasa5K test plans, from which build_package.py selects P01-P10.

Per test plan:
  * metric scale from the room Dimension annotations: each Dimension box spans mark2.x (width) and mark3.y (height)
    SVG units and carries a label "a m x b m"; scale = a / width = b / height. The plan scale is the median over all
    labels; the spread (max relative deviation) tells whether the annotation is consistent.
  * floors (Floor groups), wall polygons, the wall bounding box in metres and the floor area (sum of Space polygons
    that are not Outdoor), image sizes of F1_original.png / F1_scaled.png versus the SVG viewBox.

Output: cc5k_test_survey.csv
"""
import csv, os, re, sys
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET

ROOT = os.environ.get("CUBICASA_DIR", "cubicasa5k")   # folder with train.txt, val.txt, test.txt
HERE = os.path.dirname(os.path.abspath(__file__))
NS = "{http://www.w3.org/2000/svg}"
MAT = re.compile(r"matrix\(([^)]+)\)")
METRIC = re.compile(r"([\d.]+)\s*m\s*x\s*([\d.]+)\s*m")


def _mat(tr):
    if not tr:
        return np.eye(3)
    m = MAT.search(tr)
    if not m:
        return np.eye(3)
    a, b, c, d, e, f = (float(v) for v in m.group(1).replace(",", " ").split())
    return np.array([[a, c, e], [b, d, f], [0, 0, 1]])


def _pts(s):
    v = [float(x) for x in s.replace(",", " ").split()]
    return np.array(v).reshape(-1, 2)


def walk(el, M, out):
    """Collect (class, polygon in SVG user units) for Wall/Space/Door/Window groups, applying transforms."""
    M = M @ _mat(el.get("transform"))
    cls = el.get("class", "")
    if el.tag == NS + "g" and cls:
        head = cls.split()[0]
        if head in ("Wall", "Space", "Door", "Window"):
            poly = el.find(NS + "polygon")
            if poly is not None and poly.get("points"):
                P = _pts(poly.get("points"))
                P = (M @ np.c_[P, np.ones(len(P))].T).T[:, :2]
                out.append((cls, P))
    if el.tag == NS + "g" and cls == "Dimension":
        # mark2.x = width, mark3.y = height (SVG units, in the Dimension's own frame: assume no scaling inside)
        marks = {g.get("id"): _mat(g.get("transform")) for g in el.iter(NS + "g") if g.get("class") == "DimensionMark"}
        txt = " ".join(t.text or "" for t in el.iter(NS + "text"))
        m = METRIC.search(txt)
        if m and "mark2" in marks and "mark3" in marks:
            sx = float(np.hypot(M[0, 0], M[1, 0]))
            w, h = marks["mark2"][0, 2] * sx, marks["mark3"][1, 2] * sx
            out.append(("_dim", (float(m.group(1)), float(m.group(2)), w, h)))
    for ch in el:
        walk(ch, M, out)


def area(P):
    x, y = P[:, 0], P[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def survey(folder):
    d = os.path.join(ROOT, folder.strip("/").replace("/", os.sep))
    svg = os.path.join(d, "model.svg")
    root = ET.parse(svg).getroot()
    vb = [float(v) for v in root.get("viewBox", "0 0 0 0").split()]
    floors = [g for g in root.iter(NS + "g") if g.get("class", "").startswith("Floorplan")]
    out = []
    walk(root, np.eye(3), out)
    dims = [v for c, v in out if c == "_dim"]
    sc = []
    for a, b, w, h in dims:
        if w > 1 and a > 0.3: sc.append(a / w)
        if h > 1 and b > 0.3: sc.append(b / h)
    sc = np.array(sc)
    scale = float(np.median(sc)) if len(sc) else float("nan")
    spread = float(np.max(np.abs(sc / scale - 1))) if len(sc) else float("nan")
    walls = [P for c, P in out if c.split()[0] == "Wall"]
    ext = [P for c, P in out if c.startswith("Wall External")]
    spaces = [(c, P) for c, P in out if c.split()[0] == "Space"]
    inside = sum(area(P) for c, P in spaces if "Outdoor" not in c)
    W = np.vstack(walls) if walls else np.zeros((1, 2))
    bb = W.max(0) - W.min(0)
    io = Image.open(os.path.join(d, "F1_original.png")).size
    isc = Image.open(os.path.join(d, "F1_scaled.png")).size
    return dict(folder=folder.strip(), category=folder.strip("/").split("/")[0], n_floors=len(floors),
                n_dims=len(dims), n_scale_samples=len(sc), scale_m_per_unit=scale, scale_spread=spread,
                n_walls=len(walls), n_ext_walls=len(ext), bbox_x_m=bb[0] * scale, bbox_y_m=bb[1] * scale,
                floor_area_m2=inside * scale ** 2, n_spaces=len(spaces),
                vb_w=vb[2], vb_h=vb[3], orig_w=io[0], orig_h=io[1], scaled_w=isc[0], scaled_h=isc[1])


if __name__ == "__main__":
    folders = [l.strip() for l in open(os.path.join(ROOT, "test.txt")) if l.strip()]
    rows = []
    for f in folders:
        try:
            rows.append(survey(f))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(folder=f, error=repr(e)[:200]))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "folder", k))
    with open(os.path.join(HERE, "cc5k_test_survey.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(rows), "plans surveyed;", sum(1 for r in rows if "error" in r), "errors")

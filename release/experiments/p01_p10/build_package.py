"""Selection of the ten CubiCasa5K test plans P01-P10, and the annotation parser the experiments share.

Selection (fixed rules, seed 2026, written to selection.csv with the eligibility counts):
  * official CubiCasa5K test split (test.txt);
  * category high_quality_architectural (clean architectural drawings);
  * one floor on the sheet;
  * metric scale recoverable from the room dimension labels, consistent within 1 %;
  * wall annotation inside the image (the Stage-1 evaluation gate: <= 2 % of wall vertices outside);
  * at least one external wall; interior floor area 60-250 m2 (residential units that make sense as a 3-storey
    building);
  * stratified by floor area: 4 plans in [60, 90), 3 in [90, 140), 3 in [140, 250] m2, drawn at random.
  python build_package.py  ->  selection.csv, selection_info.json (from cc5k_test_survey.csv)
"""
import csv, os, re, sys, json
import numpy as np
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cc5k_survey as sv  # noqa: E402

ROOT = sv.ROOT
SEED = 2026
BINS = [((60, 90), 4), ((90, 140), 3), ((140, 250.001), 3)]
NS = sv.NS


def parse(folder):
    """Walls, doors, windows (polygons, SVG units) and room names with their label positions."""
    d = os.path.join(ROOT, folder.strip("/").replace("/", os.sep))
    root = ET.parse(os.path.join(d, "model.svg")).getroot()
    items, rooms = [], []

    def walk(el, M):
        M = M @ sv._mat(el.get("transform"))
        cls = el.get("class", "")
        if el.tag == NS + "g" and cls:
            head = cls.split()[0]
            if head in ("Wall", "Door", "Window", "Space"):
                poly = el.find(NS + "polygon")
                if poly is not None and poly.get("points"):
                    P = sv._pts(poly.get("points"))
                    P = (M @ np.c_[P, np.ones(len(P))].T).T[:, :2]
                    items.append((head, cls, P))
                    if head == "Space":
                        name = None
                        for g in el.iter(NS + "g"):
                            if "NameLabel" in (g.get("class") or ""):
                                t = g.find(NS + "text")
                                if t is not None and (t.text or "").strip():
                                    name = t.text.strip(); break
                        if name:
                            rooms.append((name, P.mean(0), cls))
        for ch in el:
            walk(ch, M)

    walk(root, np.eye(3))
    return d, items, rooms


def eligible(row, folder):
    try:
        if row["category"] != "high_quality_architectural": return "category"
        if int(row["n_floors"]) != 1: return "floors"
        if not row["scale_m_per_unit"] or row["scale_m_per_unit"] == "nan": return "no scale"
        if float(row["scale_spread"]) > 0.01: return "scale spread"
        if int(row["n_ext_walls"]) < 1: return "no external wall"
        a = float(row["floor_area_m2"])
        if not 60 <= a <= 250: return "area"
        _, items, _ = parse(folder)
        W = np.vstack([P for h, _, P in items if h == "Wall"])
        w, h = float(row["scaled_w"]), float(row["scaled_h"])
        out = ((W[:, 0] < -1) | (W[:, 1] < -1) | (W[:, 0] > w + 1) | (W[:, 1] > h + 1)).mean()
        if out > 0.02: return "walls outside image"
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"error {e!r}"[:60]


def select():
    rows = list(csv.DictReader(open(os.path.join(HERE, "cc5k_test_survey.csv"), encoding="utf-8")))
    reasons, ok = {}, []
    for r in rows:
        why = eligible(r, r["folder"])
        reasons[why] = reasons.get(why, 0) + 1
        if why == "ok":
            ok.append(r)
    rng = np.random.default_rng(SEED)
    picked = []
    for (lo, hi), n in BINS:
        pool = sorted([r for r in ok if lo <= float(r["floor_area_m2"]) < hi], key=lambda r: r["folder"])
        idx = rng.permutation(len(pool))[:n]
        picked += [dict(pool[i], bin=f"{lo}-{int(hi)}", pool=len(pool)) for i in sorted(idx)]
    picked.sort(key=lambda r: float(r["floor_area_m2"]))
    for k, r in enumerate(picked, 1):
        r["code"] = f"P{k:02d}"
    return picked, reasons, len(ok)


def main():
    picked, reasons, n_ok = select()
    names, meta = {}, []
    for r in picked:
        _, items, rooms = parse(r["folder"])
        scale = float(r["scale_m_per_unit"])
        W = np.vstack([P for h, _, P in items if h == "Wall"]) * scale
        (x0, y0), (x1, y1) = W.min(0), W.max(0)
        for nm, _, _ in rooms:
            for tok in re.split(r"[+/ ,]", nm.upper()):
                tok = re.sub(r"\d+$", "", tok.strip(". "))
                if tok:
                    names[tok] = names.get(tok, 0) + 1
        meta.append(dict(code=r["code"], folder=r["folder"].strip(), area_bin=r["bin"], pool=r["pool"],
                         floor_area_m2=round(float(r["floor_area_m2"]), 1), wall_bbox_m=f"{x1 - x0:.2f} x {y1 - y0:.2f}",
                         scale_m_per_px=round(scale, 5), n_walls=r["n_walls"], n_rooms=len(rooms)))
    with open(os.path.join(HERE, "selection.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(meta[0])); w.writeheader(); w.writerows(meta)
    json.dump(dict(seed=SEED, bins=[[list(b), n] for b, n in BINS], eligible=n_ok, reasons=reasons,
                   room_tokens=dict(sorted(names.items(), key=lambda kv: -kv[1]))),
              open(os.path.join(HERE, "selection_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"eligible {n_ok}; reasons {reasons}")
    for m_ in meta:
        print(m_)


if __name__ == "__main__":
    main()

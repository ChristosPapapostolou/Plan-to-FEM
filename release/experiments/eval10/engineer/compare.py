"""Engineer vertical members (registered formwork) vs the Plan-to-FEM storey-1 layout (true-scale arm).

Matching: an engineer member is recovered if a Plan-to-FEM column point or wall-panel base segment lies
within d of its section polygon (d = 0.5 and 1.0 m); a Plan-to-FEM member is supported by the engineer if it
lies within d of an engineer section.  Engineer members outside the plan image (outside the architect's
drawing we used) are excluded.  Chance baseline: the same number of columns as Plan-to-FEM placed uniformly
at random on the Stage-1 wall mask, plus the Plan-to-FEM walls (200 draws), so the column placement is
judged against "a column anywhere on a wall".  Wall-panel base segments use the wall axis.
The digitized engineer members and the drawings are not redistributed.
  python compare.py  ->  engineer/compare.json, engineer/compare_<plan>.png
"""
import json, os
import numpy as np
from PIL import Image, ImageDraw


# --- minimal planar geometry (no shapely in the project environment) ---
def _seg_pt(p, a, b):
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    ab = b - a; t = 0.0 if not ab.any() else float(np.clip((p - a) @ ab / (ab @ ab), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))

def _inside(p, P):
    x, y = p; c = False
    for i in range(len(P)):
        (x1, y1), (x2, y2) = P[i], P[(i + 1) % len(P)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c

def _cross(a, b, c, d):
    o = lambda p, q, r: np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return o(a, b, c) != o(a, b, d) and o(c, d, a) != o(c, d, b)

class Poly:
    def __init__(self, pts):
        self.pts = [tuple(map(float, q)) for q in pts]
        P = np.array(self.pts); x, y = P[:, 0], P[:, 1]
        self.area = abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2
        self.centroid = (float(x.mean()), float(y.mean()))
    def edges(self):
        return [(self.pts[i], self.pts[(i + 1) % len(self.pts)]) for i in range(len(self.pts))]
    def dist_point(self, p):
        return 0.0 if _inside(p, self.pts) else min(_seg_pt(p, a, b) for a, b in self.edges())
    def dist_seg(self, a, b):
        if _inside(a, self.pts) or _inside(b, self.pts) or any(_cross(a, b, c, d) for c, d in self.edges()):
            return 0.0
        return min([_seg_pt(a, c, d) for c, d in self.edges()] + [_seg_pt(b, c, d) for c, d in self.edges()]
                   + [_seg_pt(q, a, b) for q in self.pts])
    def distance(self, g):
        return self.dist_point(g) if len(g) == 2 and not isinstance(g[0], tuple) else self.dist_seg(*g)

HERE = os.path.dirname(os.path.abspath(__file__)); E = os.path.dirname(HERE)
PLANS = {"houseA_ground_fw": "plan_01_houseA_ground", "houseA_first_fw": "plan_02_houseA_first",
         "villa_v1_fw": "plan_08_villa_v1", "villa_v3_fw": "plan_09_villa_v3", "villa_v5_fw": "plan_10_villa_v5"}
DS = (0.5, 1.0); RNG = np.random.default_rng(2026)


def engineer(pre, img_shape):
    d = json.load(open(os.path.join(HERE, pre + ".json"), encoding="utf-8"))
    reg = json.load(open(os.path.join(HERE, pre + "_reg.json")))
    dy, dx = reg["shift_px"]; H, W = img_shape
    out = []
    for c in d["columns"]:
        P = Poly([(x + dx * 0.02, y + dy * 0.02) for x, y in c["points"]])
        cx, cy = P.centroid
        out.append(dict(poly=P, inside=0 <= cx <= W * 0.02 and 0 <= cy <= H * 0.02, area=P.area))
    return out, reg


def model(plan):
    m = json.load(open(os.path.join(E, "runs", "true", plan, "model_fem.json")))
    N = {n["id"]: n for n in m["nodes"]}
    cols = [(N[f["start_node"]]["x"], N[f["start_node"]]["y"]) for f in m["frame_members"]
            if f["type"] == "column" and f.get("story") == 0]
    walls = []
    for w in m["wall_panels"]:
        if w.get("story") != 0 or w.get("role", "shear") != "shear" and not w.get("is_shear_wall"):
            continue
        z0 = min(N[k]["z"] for k in w["nodes"]); b = [N[k] for k in w["nodes"] if N[k]["z"] == z0]
        walls.append(dict(seg=((b[0]["x"], b[0]["y"]), (b[1]["x"], b[1]["y"])), t=w.get("thickness_m", 0.25)))
    return cols, walls


def scores(eng, cols, walls, d):
    members = cols + [w["seg"] for w in walls]
    E_in = [e for e in eng if e["inside"]]
    rec = sum(any(e["poly"].distance(g) <= d for g in members) for e in E_in) / max(len(E_in), 1)
    rec_cols = sum(any(e["poly"].distance(g) <= d for g in cols) for e in E_in) / max(len(E_in), 1)
    sup_c = sum(any(e["poly"].distance(c) <= d for e in eng) for c in cols) / max(len(cols), 1)
    sup_w = sum(any(e["poly"].distance(w["seg"]) <= d for e in eng) for w in walls) / max(len(walls), 1)
    return rec, rec_cols, sup_c, sup_w


def main():
    rows, J = [], {}
    for pre, plan in PLANS.items():
        img = Image.open(os.path.join(E, "images", plan + ".png")).convert("RGB")
        eng, reg = engineer(pre, (img.height, img.width))
        cols, walls = model(plan)
        mask = np.asarray(Image.open(os.path.join(E, "stage1", plan, "output_mask.png")).convert("L")) > 127
        ys, xs = np.nonzero(mask)
        res = {}
        for d in DS:
            r = scores(eng, cols, walls, d)
            base = []
            for _ in range(200):
                k = RNG.choice(len(xs), len(cols), replace=False)
                rc = [(xs[i] * 0.02, ys[i] * 0.02) for i in k]
                base.append(scores(eng, rc, walls, d))
            b = np.mean(base, axis=0)
            res[d] = dict(recall=r[0], recall_columns_only=r[1], col_support=r[2], wall_support=r[3],
                          chance_recall=b[0], chance_recall_columns_only=b[1], chance_col_support=b[2])
        E_in = [e for e in eng if e["inside"]]
        info = dict(n_engineer=len(eng), n_engineer_in_image=len(E_in), engineer_area_m2=round(sum(e["area"] for e in E_in), 2),
                    n_cols=len(cols), n_walls=len(walls),
                    ptf_area_m2=round(len(cols) * 0.0625 + sum(float(np.hypot(w["seg"][1][0] - w["seg"][0][0], w["seg"][1][1] - w["seg"][0][1])) * w["t"] for w in walls), 2),
                    registration=reg, scores={str(k): {kk: round(float(vv), 3) for kk, vv in v.items()} for k, v in res.items()})
        J[plan] = info
        rows.append((plan, info))
        # figure
        dr = ImageDraw.Draw(img, "RGBA")
        for e in eng:
            dr.polygon([(x / 0.02, y / 0.02) for x, y in e["poly"].pts], fill=(220, 30, 30, 140), outline=(200, 0, 0))
        for w in walls:
            (x1, y1), (x2, y2) = w["seg"]
            dr.line([(x1 / 0.02, y1 / 0.02), (x2 / 0.02, y2 / 0.02)], fill=(30, 90, 220, 200), width=7)
        for c in cols:
            dr.rectangle([c[0] / 0.02 - 6, c[1] / 0.02 - 6, c[0] / 0.02 + 6, c[1] / 0.02 + 6], fill=(30, 90, 220, 230))
        img.save(os.path.join(HERE, f"compare_{plan}.png"))
    json.dump(J, open(os.path.join(HERE, "compare.json"), "w"), indent=1, default=float)
    for plan, i in rows:
        s5, s10 = i["scores"]["0.5"], i["scores"]["1.0"]
        print(f"{plan:22s} eng {i['n_engineer_in_image']}/{i['n_engineer']} ({i['engineer_area_m2']} m2)  ptf {i['n_cols']}c+{i['n_walls']}w ({i['ptf_area_m2']} m2) | "
              f"recall@0.5 {s5['recall']:.2f} (chance {s5['chance_recall']:.2f}; cols only {s5['recall_columns_only']:.2f} vs {s5['chance_recall_columns_only']:.2f}) "
              f"@1.0 {s10['recall']:.2f} ({s10['chance_recall']:.2f}) | col support@0.5 {s5['col_support']:.2f} (chance {s5['chance_col_support']:.2f}) @1.0 {s10['col_support']:.2f} ({s10['chance_col_support']:.2f}) | wall support@0.5 {s5['wall_support']:.2f}")


if __name__ == "__main__":
    main()

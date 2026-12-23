"""Principal-angle estimate of Stage 2 (mask_principal_angle) with and without smoothing, on the sweep masks.
  python angle_eval.py [runs_dir]  ->  angle_eval.csv; prints error against the applied skew per sigma."""
import csv, glob, os, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SIG = (0, 3, 5)

def ang(mask, s):
    m = (mask > 127).astype(np.float32)
    if s: m = cv2.GaussianBlur(m, (0, 0), s)
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy); sel = mag > 1e-3
    if not sel.any(): return 0.0
    phi = np.arctan2(gy[sel], gx[sel]); w = mag[sel]
    return float(np.degrees(np.arctan2((w * np.sin(4 * phi)).sum(), (w * np.cos(4 * phi)).sum()) / 4.0))

def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
    rows = []
    for d in sorted(glob.glob(os.path.join(runs, "*", "*"))):
        code, cond = d.split(os.sep)[-2:]
        if not os.path.exists(os.path.join(d, "output_mask.png")): continue
        true = -float(cond[3:]) if cond.startswith("rot") else (0.0 if cond in ("clean", "half") or cond[:4] in ("nois", "blur", "jpeg") else None)
        r = dict(code=code, cond=cond, true=true)
        for f in ("output_mask", "gt_mask"):
            m = cv2.imread(os.path.join(d, f + ".png"), 0)
            for s in SIG: r[f"{f[:2]}_s{s}"] = round(ang(m, s), 3)
        rows.append(r)
    with open(os.path.join(HERE, "angle_eval.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for cond in sorted({r["cond"] for r in rows}):
        rs = [r for r in rows if r["cond"] == cond]
        t = rs[0]["true"]
        line = f"{cond:12s} n={len(rs):2d} true={t}  "
        for s in SIG:
            v = np.array([r[f"ou_s{s}"] for r in rs])
            line += f"| s{s}: med {np.median(v):+.2f} max|.| {np.abs(v).max():.2f} >5: {(np.abs(v) > 5).sum()} "
        print(line)


if __name__ == "__main__":
    main()

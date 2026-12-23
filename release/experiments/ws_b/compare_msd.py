# -*- coding: utf-8 -*-
"""Paired comparison of two MSD runs (msd_<a>.csv vs msd_<b>.csv)."""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(v):
    return {int(r["id"]): r for r in csv.DictReader(open(os.path.join(HERE, f"msd_{v}.csv")))}


def f(r, k):
    try:
        return float(r[k])
    except (TypeError, ValueError, KeyError):
        return np.nan


a, b = sys.argv[1], sys.argv[2]
A, B = load(a), load(b)
ids = sorted(set(A) & set(B))
print(f"{len(ids)} paired plans")

rows = [("coherence score", "score", "mean"), ("storey-1 columns", "n_cols", "median"),
        ("columns per 100 m2", "cols_per_100m2", "median"), ("floor area per column (m2)", "area_per_col", "median"),
        ("nearest-neighbour spacing (m)", "nn_spacing", "median"), ("columns at 400 mm", "n_400", "sum"),
        ("concrete (m3/m2)", "conc_m3_per_m2", "median"), ("column concrete (m3/m2)", "col_m3_per_m2", "median"),
        ("T1 (s)", "T1", "median"), ("max gravity deflection (mm)", "max_uz_mm", "max"),
        ("max beam mid-span (mm)", "max_beam_mid_mm", "max"), ("floating members", "n_float_members", "sum")]
agg = dict(mean=np.nanmean, median=np.nanmedian, sum=np.nansum, max=np.nanmax)
print(f"{'':32s}{a:>18s}{b:>18s}")
for lab, k, g in rows:
    va = np.array([f(A[i], k) for i in ids]); vb = np.array([f(B[i], k) for i in ids])
    print(f"{lab + ' (' + g + ')':32s}{agg[g](va):>18.3f}{agg[g](vb):>18.3f}")
ra = np.array([f(A[i], "n_cols") for i in ids]); rb = np.array([f(B[i], "n_cols") for i in ids])
print(f"column count ratio {b}/{a}: median {np.nanmedian(rb / ra):.3f}, IQR {np.nanpercentile(rb / ra, 25):.3f}-{np.nanpercentile(rb / ra, 75):.3f}")
ok_a = sum(A[i]["ok"] == "True" for i in ids); ok_b = sum(B[i]["ok"] == "True" for i in ids)
print(f"models solved: {ok_a} / {ok_b}")
for c in ["lateral_lines", "eccentricity", "beam_support", "slab_span", "column_continuity", "orphan_nodes"]:
    fa = sum(A[i][c] == "fail" for i in ids); fb = sum(B[i][c] == "fail" for i in ids)
    wa = sum(A[i][c] == "warn" for i in ids); wb = sum(B[i][c] == "warn" for i in ids)
    print(f"  {c:18s} fail {fa:4d} -> {fb:4d}   warn {wa:4d} -> {wb:4d}")
ds = np.array([f(B[i], "score") - f(A[i], "score") for i in ids])
print(f"score change: lower on {int((ds < -1e-9).sum())}, equal on {int((abs(ds) <= 1e-9).sum())}, higher on {int((ds > 1e-9).sum())}")
src = {}
for i in ids:
    for k, v in json.loads(B[i]["cols_by_source"] or "{}").items():
        src[k] = src.get(k, 0) + v
print(f"{b} columns by source: {dict(sorted(src.items()))}")
sz = {}
for i in ids:
    for k, v in json.loads(B[i]["size_hist"] or "{}").items():
        sz[k] = sz.get(k, 0) + v
print(f"{b} sizes (mm: count): {dict(sorted(sz.items(), key=lambda t: int(t[0])))}")

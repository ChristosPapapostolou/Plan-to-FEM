"""Print the per-plan results of run_eval10.py for both scale arms."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
for arm in ("estimated", "true"):
    print("==", arm)
    print(f"{'plan':22s} {'m/px':>6s} {'k':>5s} {'area':>6s} {'score':>5s} {'cols':>4s} {'m2/col':>6s} {'conc':>5s} "
          f"{'swX%':>5s} {'swY%':>5s} {'T1':>6s} {'crT1':>6s} {'EC8':>5s} {'torAcc':>6s} {'r/ls':>5s} flex  not-pass")
    for p in sorted(os.listdir(os.path.join(HERE, "runs", arm))):
        rp = os.path.join(HERE, "runs", arm, p, "record.json")
        if not os.path.exists(rp): continue
        r = json.load(open(rp)); t = r.get("torsion") or {}; ck = r.get("checks") or {}; sw = r.get("sw_selection") or {}
        tor = max(r.get("torsion_ratio_X_acc") or 0, r.get("torsion_ratio_Y_acc") or 0)
        bad = ",".join(f"{k}:{v}" for k, v in ck.items() if v != "pass")
        print(f"{p[5:]:22s} {r.get('scale_m_per_px') or 0:6.4f} {r.get('scale_factor') or 1:5.2f} {r.get('area_m2') or 0:6.1f} "
              f"{r.get('score') or 0:5.2f} {r.get('n_cols') or 0:4d} {r.get('area_per_col') or 0:6.1f} {r.get('conc_m3_per_m2') or 0:5.3f} "
              f"{100 * (sw.get('ratio_x') or 0):5.2f} {100 * (sw.get('ratio_y') or 0):5.2f} {r.get('T1') or 0:6.3f} "
              f"{r.get('cr_T1') or 0:6.3f} {r.get('EC8_T1_walls') or 0:5.3f} {tor:6.2f} {t.get('r_over_ls') or 0:5.2f} "
              f"{str(t.get('flexible'))[:1]:4s}  {bad} {r.get('error') or ''}")

"""House A, true scale, re-exported at the storey height of the engineer's report (3.30 m) for the period comparison."""
import contextlib, io, json, os, shutil, subprocess, sys
REPO = os.environ.get("PLAN2FEM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))); HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(REPO, "tools"), os.path.join(EXP, "ws_b")]
import opensees_check  # noqa: E402
for p in ("plan_01_houseA_ground", "plan_02_houseA_first"):
    src = os.path.join(HERE, "runs", "true", p); d = os.path.join(HERE, "runs", "true_h33", p); os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(src, "floor_enriched.json"), d)
    subprocess.run([sys.executable, "etabs/export.py", "-i", os.path.join(d, "floor_enriched.json"), "-o",
                    os.path.join(d, "model_fem.json"), "--stories", "2", "--floor-height", "3.3"], cwd=REPO, check=True,
                   capture_output=True)
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for tag, kw in (("uncracked", {}), ("cracked", dict(crack=0.5))):
            r = opensees_check.analyse(os.path.join(d, "model_fem.json"), conform=True, beam_sub=4, acc_ecc=0.0, **kw)
            out[tag] = {k: r.get(k) for k in ("ok", "T1", "T_X", "T_Y", "W_seismic_kN", "EC8_T1_walls")}
    json.dump(out, open(os.path.join(d, "periods.json"), "w"), indent=1)
    print(p, json.dumps(out))

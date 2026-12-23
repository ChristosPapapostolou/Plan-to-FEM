"""Pooled engineer-comparison scores from compare.json (count-weighted). python pooled.py [compare.json]"""
import json, sys, os
J = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare.json")))
ne = sum(v["n_engineer_in_image"] for v in J.values()); nc = sum(v["n_cols"] for v in J.values()); nw = sum(v["n_walls"] for v in J.values())
print(f"engineer {ne}, Plan-to-FEM {nc} columns + {nw} walls")
for d in ("0.5", "1.0"):
    w = lambda k, n: sum(v["scores"][d][k] * v[n] for v in J.values()) / sum(v[n] for v in J.values())  # noqa: E731
    print(f"d={d}: recall {w('recall','n_engineer_in_image'):.2f} ({w('chance_recall','n_engineer_in_image'):.2f})  "
          f"cols only {w('recall_columns_only','n_engineer_in_image'):.2f} ({w('chance_recall_columns_only','n_engineer_in_image'):.2f})  "
          f"col support {w('col_support','n_cols'):.2f} ({w('chance_col_support','n_cols'):.2f})  wall support {w('wall_support','n_walls'):.2f}")

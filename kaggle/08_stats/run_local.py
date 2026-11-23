# run all code cells of a notebook in one namespace (local test, figures not shown)
import json, sys, matplotlib, time
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: plt.close("all")
nb = json.load(open(sys.argv[1], encoding="utf-8")); g = {}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        t = time.time(); exec(compile(c["source"], f"cell{i}", "exec"), g); print(f"--- cell {i} ok ({time.time()-t:.0f}s)", flush=True)

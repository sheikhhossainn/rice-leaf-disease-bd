"""Convert a percent-format .py file ('# %%' code cells, '# %% [markdown]' markdown cells) into a .ipynb notebook.
Usage: python py2nb.py source.py target.ipynb"""
import json, sys

src, dst = sys.argv[1], sys.argv[2]
cells, kind, buf = [], None, []

def flush():
    if kind is None: return
    text = "\n".join(buf).strip("\n")
    if kind == "markdown":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
    if text.strip():
        cells.append(dict(cell_type=kind, metadata={}, source=text,
                          **({} if kind == "markdown" else dict(outputs=[], execution_count=None))))

for line in open(src, encoding="utf-8").read().splitlines():
    if line.startswith("# %%"):
        flush(); buf = []
        kind = "markdown" if "[markdown]" in line else "code"
    else:
        buf.append(line)
flush()
nb = dict(cells=cells, nbformat=4, nbformat_minor=5,
          metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                        language_info=dict(name="python")))
json.dump(nb, open(dst, "w", encoding="utf-8"), indent=1)
print(f"{dst}: {len(cells)} cells")

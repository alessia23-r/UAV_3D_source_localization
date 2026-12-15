"""
Builds notebooks/10_power.ipynb (run from the repo root: python notebooks/make/make_10_power.py).
Placeholder: the definitive study of the transmit power, like notebooks/preliminary/preliminary_power.ipynb but with the
model chosen after the tuning, comes here later.
"""
import json
from pathlib import Path

CELLS = [
    ("md", r"""
# 10 Sources at different transmit powers
To be written: the definitive study of the transmit power, with the model chosen after the tuning (the trial with the
default config is `notebooks/preliminary/preliminary_power.ipynb`).
"""),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("10_power.ipynb").write_text(json.dumps(nb, indent=1))
print(f"10_power written, {len(CELLS)} cells")

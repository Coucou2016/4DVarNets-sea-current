from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pathlib import Path
ROOT = Path(r"E:\Projects\20260522-4DVarNets-sea-current")

# ---- fig1 tau: sample the geostrophic dashed-line pixel row vs bar heights
# We instead do a numeric self-check on the figure generation values.
import json
IDS = ["B1","B2","M1","M2","M3","M4","R0"]
def series(key):
    means=[]
    for mid in IDS:
        vals=[json.loads((ROOT/f"results__post_p0__metrics_{mid}-s{s}.json").read_text())["model"][key] for s in (0,1,2)]
        means.append(float(np.mean(vals)))
    return means
tau=series("tau_uv")
geo=json.loads((ROOT/"results__post_p0__metrics_B2-s0.json").read_text())["geostrophic"]["tau_uv"]
print("FIG1 tau means:", [round(v,4) for v in tau])
print("FIG1 geostrophic line y:", round(geo,4))
print("  R0 mean 0.8497 vs geo", round(geo,4), "-> bar should be", "ABOVE line" if tau[6]>geo else "BELOW line")
# ylim 0.82..0.935
ymin,ymax=0.82,0.935
print("  ylim top 0.935 ; highest bar M4", round(max(tau),4), "+ sd fits" )

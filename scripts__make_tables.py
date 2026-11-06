import json
import statistics as st

IDS = ["B1", "B2", "M1", "M2", "M3", "M4", "R0"]
BASE = "results__post_p0__metrics_{}-s{}.json"


def load(mid):
    return [
        json.load(open(BASE.format(mid, s), encoding="utf-8"))["model"]
        for s in (0, 1, 2)
    ]


print("| model | tau_uv | sd | rmse_uv | rmse_ssh | tau_vort | lam_x_uv |")
print("|---|---|---|---|---|---|---|")
for mid in IDS:
    runs = load(mid)
    mean = lambda k: st.mean(r[k] for r in runs)
    sd = lambda k: st.stdev(r[k] for r in runs)
    print(
        "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.1f} |".format(
            mid, mean("tau_uv"), sd("tau_uv"), mean("rmse_uv"),
            mean("rmse_ssh"), mean("tau_vort"), mean("lambda_x_uv_km")
        )
    )

geo = json.load(open("results__post_p0__metrics_B2-s0.json", encoding="utf-8"))["geostrophic"]
print()
print("geo:", {k: round(v, 4) for k, v in geo.items() if isinstance(v, float)})

print()
print("=== paired per-seed delta tau_uv vs B2 ===")
b2 = load("B2")
for mid in ["B1", "M1", "M2", "M3", "M4", "R0"]:
    runs = load(mid)
    d = [runs[s]["tau_uv"] - b2[s]["tau_uv"] for s in range(3)]
    print(mid, [round(x, 4) for x in d], "wins", sum(1 for x in d if x > 0))

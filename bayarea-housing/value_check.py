"""Why do Orinda / Lafayette / Glen Park keep ranking high, and are they good value?"""
import json, numpy as np, pandas as pd
m = pd.read_pickle("out/model.pkl"); p = m["p"].copy(); B = m["B"]
p = p[p.zhvi_sfr_now.notna() & ~p.index.isin(["94129"])].copy()
def hav(a, b, c, d):
    a, c = np.radians(a), np.radians(c); x = np.sin((c-a)/2)**2 + np.cos(a)*np.cos(c)*np.sin(np.radians(d-b)/2)**2
    return 2*3958.8*np.arcsin(np.sqrt(x))
p["mi_to_paloalto"] = hav(p.lat, p.lon, 37.4434, -122.1649)  # proxy for distance to Silicon Valley jobs
p["log_price"] = np.log(p.zhvi_sfr_now)
p["log_violent"] = np.log1p(p.violent_per_1k); p["log_density"] = np.log(p.density)
p["peak_drawdown"] = p.zhvi_sfr_now / p.zhvi_sfr_peak_2022 - 1
X = ["school_pct", "log_violent", "commute_min", "mi_to_paloalto", "log_density", "share_walk_bike", "med_hh_income"]
d = p.dropna(subset=X + ["log_price"]).copy()
d["med_hh_income"] = d.med_hh_income / 1e5
Z = (d[X] - d[X].mean()) / d[X].std()
A = np.column_stack([np.ones(len(d)), Z.values]); y = d.log_price.values
beta, *_ = np.linalg.lstsq(A, y, rcond=None)
pred = A @ beta; d["resid"] = y - pred; r2 = 1 - ((y - pred)**2).sum() / ((y - y.mean())**2).sum()
print(f"Hedonic model, n={len(d)} ZIPs, R2={r2:.2f}. Effect of +1 SD on price:")
for n, b in zip(X, beta[1:]): print(f"  {n:16s} {np.exp(b)-1:+.0%}")
d["fair_price"] = np.exp(pred)
d["vs_fair"] = np.exp(d.resid) - 1
d["own_rank"] = B.score_own.rank(ascending=False).reindex(d.index)
d["school_pctile"] = d.school_pct.rank(pct=True); d["safety_pctile"] = 1 - d.violent_per_1k.rank(pct=True)
cols = ["label", "own_rank", "zhvi_sfr_now", "fair_price", "vs_fair", "school_pct", "violent_per_1k", "commute_min", "mi_to_paloalto", "zhvi_3y", "peak_drawdown", "med_hh_income"]
pd.set_option("display.width", 250)
focus = ["94563", "94549", "94556", "94131", "94122", "94116", "94706", "94010", "94002", "94070", "94301", "94306", "94022", "94025", "94941", "94114", "94117", "94611", "94618"]
print(d.loc[[z for z in focus if z in d.index], cols].round(2).to_string())
print("\nMost under-priced vs model (score top-60 only):")
print(d[d.own_rank <= 60].sort_values("vs_fair")[cols].head(10).round(2).to_string())
print("\nElite peer set: schools >= 75% and violent <= 1.5 /1k")
peer = d[(d.school_pct >= 75) & (d.violent_per_1k <= 1.5)].sort_values("zhvi_sfr_now")
print(peer[["label", "zhvi_sfr_now", "school_pct", "violent_per_1k", "commute_min", "mi_to_paloalto", "zhvi_3y"]].round(2).to_string())
# Glen Park score breakdown vs component percentiles
R = m["R"]
for z in ["94131", "94563", "94549"]:
    src = R if z in R.index else B
    r = src.loc[z]
    print(z, {k: round(float(r[k]), 2) for k in ["commute_s", "safety", "walkable", "peers", "schools"] if k in r})
d.to_csv("out/value_check.csv")

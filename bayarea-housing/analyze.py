"""Score Bay Area ZIPs for short-term renting and long-term owning; emit tables + an HTML report."""
import sys, json, html
import numpy as np, pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
p = pd.read_csv(f"{OUT}/bay_area_zip_panel.csv", dtype={"zip": str}).set_index("zip")

NAMES = {
 "94102": "Hayes Valley / Civic Ctr / Tenderloin", "94103": "SoMa", "94104": "Financial District", "94105": "Rincon Hill / East Cut",
 "94107": "Potrero Hill / Dogpatch / South Beach", "94108": "Nob Hill / Chinatown", "94109": "Russian Hill / Nob Hill / Polk",
 "94110": "Mission / Bernal Heights", "94111": "Embarcadero / Jackson Sq", "94112": "Excelsior / Ingleside", "94114": "Castro / Noe Valley",
 "94115": "Pacific Heights / Japantown / Fillmore", "94116": "Parkside / Outer Sunset (S)", "94117": "Haight / Cole Valley / NoPa",
 "94118": "Inner Richmond / Laurel Heights", "94121": "Outer Richmond / Sea Cliff", "94122": "Inner & Outer Sunset", "94123": "Marina / Cow Hollow",
 "94124": "Bayview", "94127": "West Portal / St Francis Wood", "94129": "Presidio", "94131": "Glen Park / Diamond Heights / Twin Peaks",
 "94132": "Lakeshore / Stonestown", "94133": "North Beach / Telegraph Hill", "94134": "Visitacion Valley", "94158": "Mission Bay",
 "94611": "Oakland: Montclair / Piedmont Ave", "94618": "Oakland: Rockridge", "94610": "Oakland: Grand Lake / Crocker Highlands",
 "94612": "Oakland: Downtown / Uptown", "94607": "Oakland: West Oakland / Jack London", "94609": "Oakland: Temescal",
 "94602": "Oakland: Glenview / Dimond", "94705": "Berkeley: Claremont / Elmwood", "94707": "Berkeley / Kensington hills",
 "94708": "Berkeley hills", "94709": "Berkeley: North Berkeley / Downtown", "94710": "Berkeley: West Berkeley", "94703": "Berkeley: South / Central",
 "94704": "Berkeley: Southside", "94702": "Berkeley: West-central", "94941": "Mill Valley", "94920": "Tiburon / Belvedere", "94965": "Sausalito",
 "94904": "Kentfield / Greenbrae", "94939": "Larkspur", "94402": "San Mateo: Baywood / Aragon", "94401": "San Mateo: Downtown / North Central",
 "94403": "San Mateo: Hillsdale / Beresford", "94010": "Burlingame / Hillsborough", "94030": "Millbrae", "94301": "Palo Alto: Old PA / Downtown",
 "94306": "Palo Alto: South / College Terrace", "94303": "Palo Alto: East Meadow / Midtown", "94025": "Menlo Park", "94027": "Atherton",
 "94022": "Los Altos", "94024": "Los Altos (South)", "94563": "Orinda", "94549": "Lafayette", "94556": "Moraga", "94501": "Alameda (island)",
 "94502": "Alameda: Bay Farm", "94070": "San Carlos", "94002": "Belmont", "94062": "Redwood City: Emerald Hills / Woodside", "94063": "Redwood City: Downtown",
 "94061": "Redwood City: Farm Hill", "94040": "Mountain View (S)", "94041": "Mountain View: Downtown / Old MV", "94043": "Mountain View (N)",
 "94404": "Foster City", "94530": "El Cerrito", "94608": "Emeryville", "94706": "Albany", "94526": "Danville", "94506": "Danville (Blackhawk)",
 "94583": "San Ramon", "94566": "Pleasanton", "94588": "Pleasanton (N)", "94028": "Portola Valley", "94087": "Sunnyvale (S)", "95014": "Cupertino",
 "94941 ": "", "94044": "Pacifica", "94015": "Daly City (Westlake)", "94005": "Brisbane", "94066": "San Bruno", "94080": "South San Francisco",
 "94925": "Corte Madera", "94930": "Fairfax", "94960": "San Anselmo", "94901": "San Rafael", "94595": "Walnut Creek (Rossmoor)", "94596": "Walnut Creek",
 "94597": "Walnut Creek (N)", "94598": "Walnut Creek (E)", "94523": "Pleasant Hill", "95070": "Saratoga", "95030": "Los Gatos", "95032": "Los Gatos (E)",
}
p["label"] = [NAMES.get(z, c) for z, c in zip(p.index, p.city)]
p["region"] = np.select([p.county.eq("San Francisco County"), p.county.isin(["San Mateo County", "Santa Clara County"])],
                        ["San Francisco", "Peninsula & South Bay"], "East Bay & Marin")

# ---------------------------------------------------------------- finances
HH = json.load(open("household.json"))  # local, git-ignored
INCOME_HIM, INCOME_HER = HH["income_1"], HH["income_2"]
BASE_HIM = HH["base_1"]
WORK_LABEL = HH["work_label"]


def bracket_tax(x, brackets):
    t, lo = 0.0, 0.0
    for hi, r in brackets:
        if x > lo:
            t += (min(x, hi) - lo) * r
        lo = hi
    return t

gross = INCOME_HIM + INCOME_HER
# Federal MFJ 2026 brackets (IRS Rev. Proc. 2025-32), standard deduction $32,200 (SALT cap phases down to $10k at this income)
fed = bracket_tax(gross - 32_200, [(24_800, .10), (100_800, .12), (211_400, .22), (403_550, .24), (512_450, .32), (768_700, .35), (1e12, .37)])
# California MFJ (2025 brackets, indexed ~ +3% for 2026 is immaterial here), standard deduction ~$11,400
ca = bracket_tax(gross - 11_400, [(22_158, .01), (52_528, .02), (82_904, .04), (115_084, .06), (145_448, .08), (742_958, .093), (891_542, .103), (1_485_906, .113), (1e12, .123)])
ss = 0.062 * min(INCOME_HIM, 184_500) + 0.062 * min(INCOME_HER, 184_500)
medicare = 0.0145 * gross + 0.009 * max(gross - 250_000, 0)
sdi = 0.013 * gross
tax = fed + ca + ss + medicare + sdi
net = gross - tax
fin = dict(gross=gross, fed=fed, ca=ca, fica=ss + medicare, sdi=sdi, tax=tax, net=net, net_m=net / 12, gross_m=gross / 12)
# Rent bands: 20% / 25% / 30% of household gross
fin["rent_comfort"], fin["rent_stretch"], fin["rent_max"] = (gross / 12 * k for k in (0.20, 0.25, 0.30))

# Buying: lenders typically count base salary only until there's a 2-yr RSU history at the employer
RATE, PTAX, INS = 0.0625, 0.0118, 0.0035


def max_price(down, piti_cap):
    r = RATE / 12; n = 360
    pay_per_loan = r / (1 - (1 + r) ** -n)
    # price P: (P-down)*pay + P*(PTAX+INS)/12 <= cap
    return (piti_cap + down * pay_per_loan) / (pay_per_loan + (PTAX + INS) / 12)

lender_cap = 0.43 * (BASE_HIM + INCOME_HER) / 12              # back-end DTI on base income only (no other debts)
comfort_cap = 0.40 * fin["net_m"]                            # housing <= 40% of after-tax income incl. RSUs
scen = []
for down in (200_000, 400_000, 600_000, 900_000):
    scen.append(dict(down=down, lender=max_price(down, lender_cap), comfort=max_price(down, comfort_cap)))
fin["lender_cap"], fin["comfort_cap"], fin["scen"] = lender_cap, comfort_cap, scen

# ---------------------------------------------------------------- scoring
def pr(s, higher_better=True):
    return s.rank(pct=True, ascending=higher_better)

p["safety"] = 0.6 * pr(np.log1p(p.violent_per_1k), False) + 0.4 * pr(np.log1p(p.property_per_1k), False)
p["walkable"] = (pr(p.share_walk_bike) + pr(p.share_transit) + pr(np.log(p.density))) / 3
p["peers"] = (pr(p.share_25_39) + pr(p.share_ba_plus)) / 2
p["commute_s"] = pr(p.commute_min, False)
p["schools"] = pr(p.school_pct)
# AI-competition heat: how much faster this ZIP's rents & values rose in the past year than the Bay Area median,
# plus how concentrated computer/math workers already are
p["heat"] = (pr(p.rent_yoy) + pr(p.zhvi_yoy) + pr(p.share_computer_math)) / 3

R = p[p.rent_now.notna()].copy()
R["value_s"] = pr(R.rent_now, False)
R["score_rent"] = 100 * (0.30 * R.commute_s + 0.20 * R.safety + 0.20 * R.walkable + 0.15 * R.peers + 0.15 * R.value_s)
R["score_rent_nocost"] = 100 * (0.35 * R.commute_s + 0.25 * R.safety + 0.25 * R.walkable + 0.15 * R.peers)
R = R.sort_values("score_rent", ascending=False)

B = p[p.zhvi_sfr_now.notna() & ~p.index.isin(["94129"])].copy()  # Presidio: federal land, leasehold only
B["score_own"] = 100 * (0.25 * B.schools + 0.25 * B.safety + 0.25 * B.commute_s + 0.15 * B.walkable + 0.10 * B.peers)
B = B.sort_values("score_own", ascending=False)
# Same QoL with a lighter commute weight (hybrid schedule / wife's job elsewhere)
B["score_own_hybrid"] = 100 * (0.30 * B.schools + 0.30 * B.safety + 0.10 * B.commute_s + 0.15 * B.walkable + 0.15 * B.peers)

R.to_csv(f"{OUT}/rent_scores.csv"); B.to_csv(f"{OUT}/own_scores.csv")

# ---------------------------------------------------------------- evidence for "AI competition"
sf = p[p.county.eq("San Francisco County") & p.rent_yoy.notna()]
ev = {}
ev["rent_yoy_by_region"] = p.groupby("region").rent_yoy.median().to_dict()
ev["zhvi_yoy_by_region"] = p.groupby("region").zhvi_yoy.median().to_dict()
ev["corr_rentyoy_dist"] = float(p[["rent_yoy", "miles_to_hq"]].dropna().corr(method="spearman").iloc[0, 1])
ev["corr_rentyoy_tech"] = float(p[["rent_yoy", "share_computer_math"]].dropna().corr(method="spearman").iloc[0, 1])
ev["corr_sf_rentyoy_tech"] = float(sf[["rent_yoy", "share_computer_math"]].corr(method="spearman").iloc[0, 1])
ev["n_zip"] = int(p.rent_yoy.notna().sum())

# Monthly regional rent index (median ZIP, ZIPs with full history), Jan-2022 = 100
z = pd.read_csv(f"{DATA}/zori_zip.csv", dtype={"RegionName": str}).set_index("RegionName")
z = z.loc[z.index.intersection(p.index)]
mcols = [c for c in z.columns if c[:2] == "20" and c >= "2022-01"]
z = z[mcols].dropna()
idx = z.div(z["2022-01-31"], axis=0) * 100
series = idx.groupby(p.region.reindex(idx.index)).median().T
series.index = series.index.str[:7]

# ---------------------------------------------------------------- report helpers
def money(x):
    return "—" if pd.isna(x) else f"${x:,.0f}"

def pct(x, d=0):
    return "—" if pd.isna(x) else f"{x*100:+.{d}f}%"

COLORS = {"San Francisco": "var(--s1)", "Peninsula & South Bay": "var(--s2)", "East Bay & Marin": "var(--s3)"}

def line_chart(df):
    W, H, L, Rm, T, Bm = 760, 300, 48, 190, 16, 34
    x = np.arange(len(df)); ymin, ymax = np.floor(df.min().min() / 5) * 5, np.ceil(df.max().max() / 5) * 5
    X = lambda i: L + i / (len(df) - 1) * (W - L - Rm)
    Y = lambda v: T + (ymax - v) / (ymax - ymin) * (H - T - Bm)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Rent index by region, Jan 2022 = 100">']
    for v in np.arange(ymin, ymax + 1, 5):
        out.append(f'<line x1="{L}" x2="{W-Rm}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/><text x="{L-6}" y="{Y(v)+4:.1f}" class="ax" text-anchor="end">{v:.0f}</text>')
    for i, m in enumerate(df.index):
        if m.endswith("-01"):
            out.append(f'<text x="{X(i):.1f}" y="{H-12}" class="ax" text-anchor="middle">{m[:4]}</text>')
    ends = []
    for reg in df.columns:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(df[reg]))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS[reg]}" stroke-width="2"/>')
        ends.append([Y(df[reg].iloc[-1]), reg, df[reg].iloc[-1]])
    ends.sort()
    for k in range(1, len(ends)):  # de-collide end labels
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 15)
    for yy, reg, v in ends:
        out.append(f'<text x="{W-Rm+8}" y="{yy+4:.1f}" class="lab">{reg} {v:.0f}</text>')
    # hover targets
    for i, m in enumerate(df.index):
        tip = f"{m}: " + "; ".join(f"{r} {df[r].iloc[i]:.1f}" for r in df.columns)
        out.append(f'<rect x="{X(i)-4:.1f}" y="{T}" width="8" height="{H-T-Bm}" class="hit"><title>{tip}</title></rect>')
    out.append("</svg>")
    return "".join(out)

def scatter(df):
    W, H, L, Rm, T, Bm = 720, 340, 52, 20, 16, 40
    xmax = 50; ymin, ymax = -0.10, 0.35
    X = lambda v: L + min(v, xmax) / xmax * (W - L - Rm)
    Y = lambda v: T + (ymax - v) / (ymax - ymin) * (H - T - Bm)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Rent change past 12 months vs distance to work site">']
    for v in np.arange(-0.10, 0.351, 0.05):
        out.append(f'<line x1="{L}" x2="{W-Rm}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid{" zero" if abs(v)<1e-9 else ""}"/><text x="{L-6}" y="{Y(v)+4:.1f}" class="ax" text-anchor="end">{v*100:+.0f}%</text>')
    for v in range(0, xmax + 1, 10):
        out.append(f'<text x="{X(v):.1f}" y="{H-20}" class="ax" text-anchor="middle">{v}</text>')
    out.append(f'<text x="{(L+W-Rm)/2}" y="{H-4}" class="ax" text-anchor="middle">miles from {WORK_LABEL} (crow-fly)</text>')
    for zp, r in df.dropna(subset=["rent_yoy"]).iterrows():
        out.append(f'<circle cx="{X(r.miles_to_hq):.1f}" cy="{Y(np.clip(r.rent_yoy, ymin, ymax)):.1f}" r="4.5" fill="{COLORS[r.region]}" class="dot">'
                   f'<title>{zp} {html.escape(r.label)} — rent {money(r.rent_now)}/mo, {pct(r.rent_yoy,1)} YoY, {r.miles_to_hq:.1f} mi</title></circle>')
    out.append("</svg>")
    return "".join(out)

legend = "".join(f'<span class="lg"><i style="background:{c}"></i>{r}</span>' for r, c in COLORS.items())

def table(df, cols, fmt, head):
    h = "<tr>" + "".join(f"<th>{x}</th>" for x in head) + "</tr>"
    body = ""
    for zp, r in df.iterrows():
        body += "<tr>" + "".join(f"<td>{fmt[c](r, zp)}</td>" for c in cols) + "</tr>"
    return f'<div class="tw"><table>{h}{body}</table></div>'

F = {
 "rank": lambda r, z: "", "zip": lambda r, z: z, "label": lambda r, z: html.escape(r.label),
 "score_rent": lambda r, z: f"{r.score_rent:.0f}", "score_own": lambda r, z: f"{r.score_own:.0f}",
 "score_own_hybrid": lambda r, z: f"{r.score_own_hybrid:.0f}",
 "rent_now": lambda r, z: money(r.rent_now), "rent_yoy": lambda r, z: pct(r.rent_yoy),
 "commute": lambda r, z: f"{r.commute_min:.0f} min <span class=m>{html.escape(r.commute_mode)}</span>",
 "violent": lambda r, z: f"{r.violent_per_1k:.1f}" + ("*" if str(r.crime_source).startswith("imputed") else ""),
 "property": lambda r, z: f"{r.property_per_1k:.0f}",
 "walk": lambda r, z: f"{r.share_walk_bike*100:.0f}% / {r.share_transit*100:.0f}%",
 "age": lambda r, z: f"{r.share_25_39*100:.0f}%", "tech": lambda r, z: f"{r.share_computer_math*100:.0f}%",
 "school": lambda r, z: f"{r.school_pct:.0f}%", "zhvi_sfr": lambda r, z: money(r.zhvi_sfr_now), "zhvi": lambda r, z: money(r.zhvi_now),
 "zhvi_yoy": lambda r, z: pct(r.zhvi_yoy), "heat": lambda r, z: f"{r.heat*100:.0f}",
}

with open(f"{OUT}/summary.json", "w") as f:
    json.dump({"fin": fin, "ev": ev,
               "top_rent": R.head(20)[["label", "score_rent", "rent_now", "rent_yoy", "commute_min", "commute_mode", "violent_per_1k", "property_per_1k", "heat"]].round(3).reset_index().to_dict("records"),
               "top_own": B.head(25)[["label", "score_own", "score_own_hybrid", "zhvi_sfr_now", "zhvi_yoy", "commute_min", "commute_mode", "school_pct", "violent_per_1k", "heat"]].round(3).reset_index().to_dict("records"),
               "series_last": series.iloc[-1].to_dict(), "series_2025": series.loc["2025-10"].to_dict()}, f, indent=1, default=float)

# stash for the HTML builder
pd.to_pickle(dict(p=p, R=R, B=B, fin=fin, ev=ev, series=series), f"{OUT}/model.pkl")
print(json.dumps({k: (round(v) if isinstance(v, float) else v) for k, v in fin.items() if k != "scen"}, indent=0))
for s in scen: print({k: round(v) for k, v in s.items()})
print(json.dumps(ev, indent=1))
print(series.iloc[[0, 12, 24, 36, -1]].round(1).to_string())
show = ["label", "score_rent", "rent_now", "rent_yoy", "commute_min", "commute_mode", "violent_per_1k", "property_per_1k", "share_walk_bike", "share_25_39", "heat"]
print(R[show].head(25).round(2).to_string())
show = ["label", "score_own", "score_own_hybrid", "zhvi_sfr_now", "zhvi_yoy", "commute_min", "school_pct", "violent_per_1k", "property_per_1k", "heat", "crime_source"]
print(B[show].head(30).round(2).to_string())

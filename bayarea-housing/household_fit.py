"""Compare candidate ZIPs against the household's current home: equivalent rent, both commutes, QoL.

Reads out/model.pkl (from analyze.py) and the git-ignored household.json.
"""
import json, html
import numpy as np, pandas as pd

HH = json.load(open("household.json"))
m = pd.read_pickle("out/model.pkl")
p = m["p"].copy()

def hav(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

# Caltrain stations with fastest AM ride to 4th & King (same table as build_panel.py)
CT = pd.DataFrame([
    ("SF 4th & King", 37.7766, -122.3947, 0), ("22nd St", 37.7574, -122.3924, 5), ("Bayshore", 37.7092, -122.4014, 10),
    ("South SF", 37.6576, -122.4056, 16), ("San Bruno", 37.6301, -122.4111, 20), ("Millbrae", 37.5998, -122.3866, 22),
    ("Burlingame", 37.5791, -122.3450, 27), ("San Mateo", 37.5679, -122.3238, 28), ("Hayward Park", 37.5526, -122.3091, 33),
    ("Hillsdale", 37.5378, -122.2975, 28), ("Belmont", 37.5209, -122.2758, 36), ("San Carlos", 37.5076, -122.2600, 38),
    ("Redwood City", 37.4854, -122.2319, 33), ("Menlo Park", 37.4545, -122.1823, 40), ("Palo Alto", 37.4434, -122.1649, 38),
    ("California Ave", 37.4290, -122.1419, 46), ("San Antonio", 37.4071, -122.1072, 50), ("Mountain View", 37.3943, -122.0764, 46),
    ("Sunnyvale", 37.3784, -122.0308, 52), ("Lawrence", 37.3705, -121.9972, 58), ("Santa Clara", 37.3532, -121.9366, 60),
    ("San Jose Diridon", 37.3297, -121.9025, 62)], columns=["name", "lat", "lon", "ride"]).set_index("name")
PA_RIDE = CT.at[HH["partner_station"], "ride"]
PC = HH["partner_city"]

def partner_commute(lat, lon, county):
    """Door-to-door minutes to the partner's office: best of Caltrain or driving (reverse/cross-peak)."""
    d = hav(lat, lon, CT.lat.values, CT.lon.values)
    acc = np.where(1.3 * d <= 0.9, 1.3 * d / 3 * 60, np.minimum(1.3 * d / 3 * 60, 10 + 1.3 * d / 20 * 60))
    ride = np.abs(CT.ride.values - PA_RIDE) + 2
    tot = np.where(d <= d.min() + 1.0, acc + 10 + ride + 5, np.inf)  # wait 10 (fewer reverse-direction trains), walk 5
    k = int(np.argmin(tot)); train = tot[k]
    road = 1.3 * hav(lat, lon, HH["partner_work_lat"], HH["partner_work_lon"])
    drive = 10 + min(road, 4) / 18 * 60 + max(road - 4, 0) / 38 * 60
    if county in ("Alameda County", "Contra Costa County"):
        drive += 10  # Dumbarton / San Mateo bridge approach congestion
    if county == "Marin County":
        drive += 10  # through SF / 19th Ave
    return (train, f"Caltrain ({CT.index[k]})") if train < drive else (drive, "Drive")

res = [partner_commute(r.lat, r.lon, r.county) for _, r in p.iterrows()]
p["partner_min"] = [r[0] for r in res]; p["partner_mode"] = [r[1] for r in res]

# Current home: use the household's actual situation, not the ZIP-centroid estimate
cz = HH["current_zip"]
ct_b = CT.loc[HH["current_station"]]
p.loc[cz, "commute_min"] = HH["current_station_walk_min"] + 8 + ct_b.ride + 15
p.loc[cz, "commute_mode"] = f"Caltrain ({HH['current_station']}, actual)"
p.loc[cz, "partner_min"] = HH["current_station_walk_min"] + 10 + abs(ct_b.ride - PA_RIDE) + 2 + 5
p.loc[cz, "partner_mode"] = f"Caltrain ({HH['current_station']})"
city_rates = pd.read_csv("out/city_crime_rates_2024.csv", index_col=0)
p.loc[cz, ["violent_per_1k", "property_per_1k"]] = city_rates.loc[HH["current_city"], ["violent_per_1k", "property_per_1k"]].values
p.loc[cz, "label"] = f"{HH['current_city']} (where you live now)"

trips = HH["partner_trips_per_week"] * 2
p["hh_commute_hrs_wk"] = (10 * p.commute_min + trips * p.partner_min) / 60

# Equivalent rent: your actual rent scaled by Zillow's typical-rent ratio between ZIPs
base_zori = p.at[cz, "rent_now"]
p["equiv_rent"] = HH["current_rent"] * p.rent_now / base_zori
c = p.loc[cz]
p["d_rent"] = p.equiv_rent - c.equiv_rent
p["d_hrs"] = p.hh_commute_hrs_wk - c.hh_commute_hrs_wk
# dollars per hour of household commute saved (48 working weeks)
p["usd_per_hr_saved"] = np.where(p.d_hrs < -0.25, p.d_rent * 12 / (-p.d_hrs * 48), np.nan)

R = p[p.rent_now.notna()].copy()
pr = lambda s, hb=True: s.rank(pct=True, ascending=hb)
R["commute_hh"] = pr(R.hh_commute_hrs_wk, False)
R["safety"] = 0.6 * pr(np.log1p(R.violent_per_1k), False) + 0.4 * pr(np.log1p(R.property_per_1k), False)
R["walkable"] = (pr(R.share_walk_bike) + pr(R.share_transit) + pr(np.log(R.density))) / 3
R["peers"] = (pr(R.share_25_39) + pr(R.share_ba_plus)) / 2
R["qol"] = 100 * (0.35 * R.commute_hh + 0.25 * R.safety + 0.25 * R.walkable + 0.15 * R.peers)
R = R.sort_values("qol", ascending=False)
R["qol_rank"] = np.arange(1, len(R) + 1)
R.to_csv("out/household_fit.csv")

cols = ["label", "qol", "qol_rank", "equiv_rent", "d_rent", "rent_yoy", "commute_min", "commute_mode", "partner_min", "partner_mode",
        "hh_commute_hrs_wk", "d_hrs", "usd_per_hr_saved", "violent_per_1k", "property_per_1k", "share_walk_bike", "share_25_39"]
pd.set_option("display.width", 320)
print("current:", R.loc[cz, cols].to_dict())
print(R[cols].head(25).round(2).to_string())
show = ["94010", "94401", "94402", "94030", "94403", "94002", "94070", "94063", "94301", "94306", "94025", "94041",
        "94107", "94158", "94110", "94114", "94117", "94118", "94131", "94115", "94123", "94122", "94501", "94706", "94618"]
print(R.loc[[z for z in show if z in R.index], cols].round(2).to_string())

# ---- owning, with household commute replacing the one-person commute
B = p[p.zhvi_sfr_now.notna() & ~p.index.isin(["94129"])].copy()
B["c"] = pr(B.hh_commute_hrs_wk, False)
B["safety"] = 0.6 * pr(np.log1p(B.violent_per_1k), False) + 0.4 * pr(np.log1p(B.property_per_1k), False)
B["walkable"] = (pr(B.share_walk_bike) + pr(B.share_transit) + pr(np.log(B.density))) / 3
B["peers"] = (pr(B.share_25_39) + pr(B.share_ba_plus)) / 2
B["schools"] = pr(B.school_pct)
B["own_hh"] = 100 * (0.25 * B.schools + 0.25 * B.safety + 0.25 * B.c + 0.15 * B.walkable + 0.10 * B.peers)
B = B.sort_values("own_hh", ascending=False); B.to_csv("out/household_own.csv")
oc = ["label", "own_hh", "zhvi_sfr_now", "zhvi_yoy", "zhvi_3y", "hh_commute_hrs_wk", "commute_min", "partner_min", "school_pct", "violent_per_1k"]
print(B[B.zhvi_sfr_now <= 2.4e6][oc].head(18).round(2).to_string())

# ---- HTML section for report.py
fin = m["fin"]
his_share = HH["income_1"] / (HH["income_1"] + HH["income_2"])
his_hourly = fin["net"] * his_share / (48 * 40)
money = lambda x: "—" if pd.isna(x) else (f"−${-x:,.0f}" if x < 0 else f"${x:,.0f}")
sgn = lambda x: "—" if pd.isna(x) else (f"+${x:,.0f}" if x >= 0 else f"−${-x:,.0f}")
pick = [cz, "94107", "94158", "94110", "94114", "94117", "94131", "94115", "94122", "94112", "94030", "94403", "94002", "94501"]
T = R.loc[[z for z in pick if z in R.index]]
rows = ""
for z, r in T.iterrows():
    cls = ' class="cur"' if z == cz else ""
    rows += (f"<tr{cls}><td>{z}</td><td>{html.escape(r.label)}</td><td>{r.qol_rank}</td><td>{money(r.equiv_rent)}</td><td>{'' if z == cz else sgn(r.d_rent)}</td>"
             f"<td>{r.rent_yoy*100:+.0f}%</td><td>{r.commute_min:.0f} min<span class=m>{html.escape(r.commute_mode)}</span></td>"
             f"<td>{r.partner_min:.0f} min<span class=m>{html.escape(r.partner_mode)}</span></td><td>{r.hh_commute_hrs_wk:.1f} h</td>"
             f"<td>{'' if z == cz else f'{r.d_hrs:+.1f} h'}</td><td>{'' if pd.isna(r.usd_per_hr_saved) else '$' + format(r.usd_per_hr_saved, ',.0f')}</td>"
             f"<td>{r.violent_per_1k:.1f} / {r.property_per_1k:.0f}</td></tr>")
own_rows = ""
for z, r in B[B.zhvi_sfr_now <= 2.4e6].head(10).iterrows():
    own_rows += (f"<tr><td>{z}</td><td>{html.escape(r.label)}</td><td>{r.own_hh:.0f}</td><td>{money(r.zhvi_sfr_now)}</td><td>{r.zhvi_yoy*100:+.0f}%</td>"
                 f"<td>{r.hh_commute_hrs_wk:.1f} h</td><td>{r.school_pct:.0f}%</td><td>{r.violent_per_1k:.1f}</td></tr>")
c = R.loc[cz]; n = len(R)
sec = f"""
<h2>0. Your situation: stay in {HH['current_city']}, or move?</h2>
<p>Baseline: a {HH['current_city']} 1BR at {money(HH['current_rent'])}/mo (+{money(HH['current_extras'])} car, pet and utilities). You commute by Caltrain every day; your partner goes to {html.escape(HH['partner_work_label'])} about {HH['partner_trips_per_week']*2:.1f}× a fortnight on average. Your unit is {HH['current_rent']/c.rent_now*100-100:+.0f}% vs Zillow's typical rent for {cz} ({money(c.rent_now)}), so you're paying about market.</p>
<div class="tiles">
 <div class="tile"><b>#{c.qol_rank} of {n}</b><span>{HH['current_city']}'s rank on household QoL (commute uses both of your trips)</span></div>
 <div class="tile"><b>{c.hh_commute_hrs_wk:.1f} h/wk</b><span>household commuting now: {c.commute_min:.0f} min each way for you ×10, {c.partner_min:.0f} min for her ×{HH['partner_trips_per_week']*2:.1f}</span></div>
 <div class="tile"><b>~${his_hourly:,.0f}/h</b><span>your after-tax pay per working hour (estimate). Anything that buys back commute time for less is a good trade</span></div>
 <div class="tile"><b>{c.rent_yoy*100:+.0f}%</b><span>{cz} typical rent, past 12 months (SF: {m['ev']['rent_yoy_by_region']['San Francisco']*100:+.0f}%)</span></div>
</div>
<p><b>Equivalent rent</b> is your {money(HH['current_rent'])} scaled by Zillow's typical-rent ratio between each ZIP and {cz}, i.e. roughly what a comparable unit would ask today. <b>$/hour saved</b> is the extra rent per hour of household commute saved (48 work weeks). Crime is violent / property per 1,000 residents.</p>
<div class="tw"><table><tr><th>ZIP</th><th>Area</th><th>QoL rank</th><th>Equivalent rent</th><th>vs now</th><th>Rent YoY</th><th>Your commute</th><th>Partner to {PC}</th><th>Household h/wk</th><th>vs now</th><th>$/hour saved</th><th>Crime V / P</th></tr>{rows}</table></div>
<div class="card pick"><h3 style="margin-top:0">What this means for you</h3><ul>
<li><b>{HH['current_city']} is a sound choice.</b> It's safe, your rent is fair, and Caltrain serves both of you. Moving elsewhere on the Peninsula (San Mateo, Millbrae, Belmont) changes almost nothing. The cost of staying is your commute: about {c.commute_min:.0f} minutes each way, {c.hh_commute_hrs_wk:.0f} household hours a week.</li>
<li><b>If the job is at the SF HQ, the best move is SF near the 22nd St / 4th & King Caltrain stations: Potrero Hill / Dogpatch (94107), Mission Bay (94158), or the Mission / Noe side.</b> Your commute drops to about 20–30 minutes by bike, Muni or walking, saving roughly 5–6 household hours a week. A comparable unit costs about $1.1–1.7k/mo more, which works out to around $50–70 per hour saved, well below what your time is worth. Your partner's occasional trip grows to about 60–65 minutes, but it's direct Caltrain from 22nd St. Potrero Hill has older, more often rent-controlled housing and is dog-friendly. Mission Bay and Dogpatch are mostly new buildings without local rent control.</li>
<li><b>Highest-QoL SF options</b> (Glen Park, Haight, Inner Richmond, Pac Heights) save about 3.5–4.5 hours a week. They make your partner's {PC} trip about 70–75 minutes (drive or Muni plus Caltrain).</li>
<li><b>Timing.</b> SF rents rose about 19% in the last five months of data, and the Peninsula index was flat last month. Each month you wait, the SF move costs more, but you're also buying at the top of a spike. In {HH['current_city']}, if your building is covered by California's AB 1482 (most apartment buildings over 15 years old), your renewal is capped at 5% + CPI, max 10%. That's the cheap option if you'd rather wait and see.</li>
<li><b>Practical costs the data can't price:</b> in SF, parking for your car is often an extra monthly charge or unavailable in older flats, and pet policies are stricter in rent-controlled buildings. Confirm both before you sign.</li>
</ul></div>
<h3>Owning, re-scored for both commutes</h3>
<div class="tw"><table><tr><th>ZIP</th><th>Area</th><th>Owner QoL (household)</th><th>Typical single-family home</th><th>Value YoY</th><th>Household h/wk</th><th>Schools</th><th>Violent /1k</th></tr>{own_rows}</table></div>
<p class="note">With your partner's {PC} trips added, <b>Belmont</b> moves into the top tier: schools at 80% meeting standards, about 34 minutes for her, Caltrain for you, and values up only 6% YoY. Lamorinda slips, because {PC} is about 1.5 hours away. Same weights as section 4: schools 25, safety 25, household commute 25, walkability 15, peers 10.</p>
"""
open("out/household_section.html", "w").write(sec)
print("his hourly", round(his_hourly))

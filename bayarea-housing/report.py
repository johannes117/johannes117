"""Render out/report.html from out/model.pkl (run analyze.py first)."""
import sys, html, json
import numpy as np, pandas as pd
sys.argv = sys.argv[:1] + ["", ""]  # analyze helpers expect argv; we import only render helpers below
OUT = "out"
HH = json.load(open("household.json"))
WORK_LABEL = HH["work_label"]
RATE = 0.0625
m = pd.read_pickle(f"{OUT}/model.pkl")
p, R, B, fin, ev, series = (m[k] for k in ("p", "R", "B", "fin", "ev", "series"))
exec(open("analyze.py").read().split("# ---------------------------------------------------------------- report helpers")[1].split("with open(")[0])

RQ = R.sort_values("score_rent_nocost", ascending=False).copy()
RQ["score_rent"] = RQ.score_rent_nocost
budget = fin["scen"][1]["comfort"]  # $400k down, comfortable payment
BB = B[B.zhvi_sfr_now <= budget * 1.1].copy()

reg_rent = ev["rent_yoy_by_region"]; reg_val = ev["zhvi_yoy_by_region"]
last_m = p.rent_last_month.dropna().iloc[0][:7]; zl = p.zhvi_last_month.dropna().iloc[0][:7]

rent_tbl = table(RQ.head(15), ["zip", "label", "score_rent", "rent_now", "rent_yoy", "commute", "violent", "property", "walk", "age"],
                 F, ["ZIP", "Area", "QoL score", f"Typical rent ({last_m})", "Rent YoY", f"Commute to {WORK_LABEL}", "Violent /1k", "Property /1k", "Walk+bike / transit commute", "Age 25–39"])
value_tbl = table(R.head(12), ["zip", "label", "score_rent", "rent_now", "rent_yoy", "commute", "violent", "property"],
                  F, ["ZIP", "Area", "Score incl. rent", "Typical rent", "Rent YoY", "Commute", "Violent /1k", "Property /1k"])
own_tbl = table(BB.head(16), ["zip", "label", "score_own", "score_own_hybrid", "zhvi_sfr", "zhvi_yoy", "commute", "school", "violent", "heat"],
                F, ["ZIP", "Area", "Owner QoL (5 days/wk office)", "Owner QoL (hybrid)", f"Typical single-family home ({zl})", "Value YoY", "Commute", "Schools: % meeting std", "Violent /1k", "AI-heat (0–100)"])
scen_rows = "".join(f"<tr><td>{money(s['down'])}</td><td>{money(s['lender'])}</td><td>{money(s['comfort'])}</td></tr>" for s in fin["scen"])

css = """
:root{--bg:#fbfaf8;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;--grid:#e6e4df;--s1:#257de0;--s2:#f47230;--s3:#00b894;--accent:#257de0}
@media (prefers-color-scheme: dark){:root{--bg:#141414;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2d2d2d;--s1:#338ced;--s2:#e76624;--s3:#00a888;--accent:#338ced}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text-primary);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
main{max-width:1060px;margin:0 auto;padding:32px 20px 80px}h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 8px;padding-top:12px;border-top:1px solid var(--grid)}h3{font-size:16px;margin:22px 0 6px}
.sub{color:var(--text-secondary);margin:0 0 20px}.card{background:var(--surface-1);border:1px solid var(--grid);border-radius:10px;padding:16px 18px;margin:14px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:14px 0}.tile{background:var(--surface-1);border:1px solid var(--grid);border-radius:10px;padding:14px}
.tile b{display:block;font-size:26px;font-variant-numeric:tabular-nums}.tile span{color:var(--text-secondary);font-size:13px}
.tw{overflow-x:auto;margin:10px 0}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;background:var(--surface-1)}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}th{color:var(--text-secondary);font-weight:600;font-size:12px}
td .m{display:block;color:var(--text-secondary);font-size:11px}.chart{width:100%;height:auto;background:var(--surface-1);border:1px solid var(--grid);border-radius:10px}
.chart .grid{stroke:var(--grid);stroke-width:1}.chart .zero{stroke:var(--text-secondary)}.chart .ax{fill:var(--text-secondary);font-size:11px}.chart .lab{fill:var(--text-primary);font-size:12px}
.chart .hit{fill:transparent}.chart .hit:hover{fill:var(--grid);opacity:.5}.chart .dot{stroke:var(--surface-1);stroke-width:2}.chart .dot:hover{r:7}
.lg{display:inline-flex;align-items:center;gap:6px;margin-right:16px;font-size:13px;color:var(--text-secondary)}.lg i{width:10px;height:10px;border-radius:50%;display:inline-block}
.note{color:var(--text-secondary);font-size:13px}ul{padding-left:20px}li{margin:4px 0}code{font-size:12px}
.pick{border-left:3px solid var(--accent)}
"""

sfy, peny, eby = reg_rent["San Francisco"], reg_rent["Peninsula & South Bay"], reg_rent["East Bay & Marin"]
sfv, penv, ebv = reg_val["San Francisco"], reg_val["Peninsula & South Bay"], reg_val["East Bay & Marin"]
sl = series.iloc[-1]

def r(z, col):
    return p.at[z, col]

doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Where to live in the Bay Area: a data-driven answer</title><style>{css}</style></head><body><main>
<h1>Where to live in the Bay Area</h1>
<p class="sub">Short-term rental vs long-term home, {HH["work_desc"]} · {len(p)} residential ZIPs in SF, San Mateo, Santa Clara, Alameda, Contra Costa and Marin counties · data through {last_m}</p>

<div class="tiles">
 <div class="tile"><b>{pct(sfy)}</b><span>SF median-ZIP asking rent, past 12 months (Zillow ZORI)</span></div>
 <div class="tile"><b>{pct(peny)} / {pct(eby)}</b><span>Same for Peninsula & South Bay / East Bay & Marin</span></div>
 <div class="tile"><b>{pct(sfv)}</b><span>SF home values YoY (ZHVI), vs {pct(penv)} Peninsula and {pct(ebv)} East Bay & Marin</span></div>
 <div class="tile"><b>{money(fin['net_m'])}</b><span>Estimated take-home per month on {money(fin["gross"])} household gross (MFJ, CA)</span></div>
</div>

<div class="card pick"><h3 style="margin-top:0">Bottom line</h3>
<ul>
<li><b>Short term (rent): live in SF, close to the 2nd St office, and rent a pre-1979 rent-controlled flat.</b> On quality of life, the west and central SF neighborhoods (Haight/Cole Valley/NoPa, Inner Richmond, Glen Park and south Noe, Pac Heights/Fillmore, Marina) beat everything else: transit commutes of about 25–35 minutes, low crime per resident and a young, educated population. Price doesn't limit you: typical asking rents of $4.2–6.3k are below a comfortable 20%-of-gross budget (~{money(fin['rent_comfort'])}/mo). What does matter is that SF rents rose {pct(sfy)} in a year. In a pre-1979 building, SF's rent ordinance caps your annual increase at a fraction of CPI, so you lock in today's rate. New-build towers (Mission Bay, Rincon Hill) are exposed to market resets, capped only by state law at 5% + CPI (max 10%).</li>
<li><b>Long term (own): don't buy in SF against AI money unless SF itself is the point.</b> SF single-family values are up {pct(sfv)} in a year. In the East Bay hills and Marin they're flat (+0–4%), yet those areas have the Bay's best schools and lowest crime. The best owner-QoL buys inside your budget are <b>Orinda, Lafayette, Moraga</b> (schools 78–85% meeting standards, violent crime under 1/1k, ~$1.7–2.0M, BART into SF) and <b>Albany</b> ($1.4M, 72%). On the Peninsula, <b>Belmont / San Carlos / Burlingame</b> (~80% schools) work if the job or your wife's work is down the Peninsula. If you insist on SF, the Sunset, Parkside and Outer Richmond ($1.7–2.1M) are the in-budget, safe choices, but you'd be bidding in the hottest market in the region.</li>
<li><b>Sequence:</b> rent in SF for 12–24 months while your RSUs build a vesting history. Lenders often won't count RSU income until there's about 2 years of it, so today you qualify on base pay. Meanwhile, watch whether the SF/East Bay gap keeps widening.</li>
</ul></div>

{open(f"{OUT}/household_section.html").read() if __import__("os").path.exists(f"{OUT}/household_section.html") else ""}
<h2>1. The AI-boom signal in the data</h2>
<p>Zillow's rent index, using the median ZIP in each region and indexed to Jan 2022 = 100, was nearly flat across the Bay until 2025, then split. As of {last_m}, SF is at <b>{sl['San Francisco']:.0f}</b>, the Peninsula & South Bay at {sl['Peninsula & South Bay']:.0f}, and the East Bay & Marin at {sl['East Bay & Marin']:.0f}.</p>
<div>{legend}</div>
{line_chart(series)}
<p class="note">Hover for monthly values. Median across ZIPs with a complete ZORI history since Jan 2022.</p>
<p>The heat is geographic: across {ev['n_zip']} ZIPs, rent growth falls with distance from SoMa (Spearman ρ = {ev['corr_rentyoy_dist']:.2f}) and rises with the share of residents in computer and math jobs (ρ = {ev['corr_rentyoy_tech']:+.2f}, ACS C24010). This is where you're competing with Anthropic and OpenAI employees. Their offices, like yours, cluster in SoMa and Mission Bay.</p>
<div>{legend}</div>
{scatter(p)}
<p class="note">Each dot is a ZIP (hover for detail). x = crow-fly miles to {WORK_LABEL}; y = 12-month change in Zillow typical asking rent.</p>

<h2>2. Your budget</h2>
<div class="card"><table>
<tr><th>Household gross</th><td>{money(fin['gross'])}</td><th>Federal income tax</th><td>{money(fin['fed'])}</td></tr>
<tr><th>CA income tax</th><td>{money(fin['ca'])}</td><th>FICA + CA SDI</th><td>{money(fin['fica']+fin['sdi'])}</td></tr>
<tr><th>Take-home / yr</th><td><b>{money(fin['net'])}</b></td><th>Take-home / mo</th><td><b>{money(fin['net_m'])}</b></td></tr>
<tr><th>Rent at 20% / 25% / 30% of gross</th><td colspan=3>{money(fin['rent_comfort'])} / {money(fin['rent_stretch'])} / {money(fin['rent_max'])} per month</td></tr>
</table>
<p class="note">Assumes married filing jointly, the 2026 federal brackets and standard deduction (at this income the SALT cap phases down to $10k, so itemizing doesn't help while renting), CA 2025 brackets, the Social Security wage base per earner, 0.9% additional Medicare, and 1.3% CA SDI. It assumes the $290k RSUs vest evenly and are taxed as wages. Not tax advice.</p>
<h3>How much house</h3>
<table><tr><th>Down payment</th><th>Max price, lender view (43% DTI on base pay only)</th><th>Max price, comfortable (housing ≤ 40% of take-home incl. RSUs)</th></tr>{scen_rows}</table>
<p class="note">Assumes a 30-year fixed at {RATE*100:.2f}% (an assumption; check current quotes), 1.18% property tax and 0.35% insurance. A loan over the conforming limit is jumbo, and lenders usually need ~2 years of RSU history before counting it.</p></div>

<h2>3. Short term: where to rent</h2>
<p>The <b>QoL score</b> is a percentile blend across all {len(R)} ZIPs that have Zillow rent data: commute 35%, safety 25% (violent 60 / property 40), walkability and urban density 25%, and peer fit 15% (age 25–39 share plus bachelor's-or-higher share). Rent is left out because every option fits your budget; it's shown for reference.</p>
{rent_tbl}
<p class="note">* = crime imputed (unincorporated area). SF crime is per ZIP: 12 months of SFPD incident locations mapped to ZIP polygons, then scaled to SF's official 2024 DOJ rate. Elsewhere it's the city-wide DOJ 2024 rate, which overstates crime in Oakland's safer hill neighborhoods and understates it in rougher pockets elsewhere. Walk/transit shares are ACS commute mode. Downtown ZIPs (94103/94104/94105) have high per-resident crime partly because few people live there.</p>
<h3>Same ranking if rent counts (15% weight on cheaper rent)</h3>
{value_tbl}
<p class="note">With rent included, Albany, Alameda and Berkeley/Oakland rise: about half the rent and none of the AI competition, at the cost of a 35–55 minute BART commute.</p>
<div class="card pick"><h3 style="margin-top:0">Renting playbook</h3><ul>
<li><b>First choice:</b> Haight / Cole Valley / NoPa (94117) or Inner Richmond / Laurel Heights (94118) for neighborhood life, or Glen Park / south Noe (94131) for quiet and safety. All are 30–35 minutes door-to-door and are mostly pre-1979 flats, so they're rent-controlled.</li>
<li><b>Shortest commute:</b> Mission Bay / South Beach (94158, 94107) at about 15–25 minutes by bike or Muni. These are mostly post-1979 buildings, so they aren't rent-controlled (state cap 5% + CPI, max 10%), and you're paying a premium to sit next to OpenAI.</li>
<li><b>Winning against AI-money renters:</b> have a pre-approved application packet ready (offer letter, last statements, credit report), apply on the day of the showing, and offer a 12–18 month term. Landlords prefer certainty over the last $200.</li>
<li><b>If you'd rather not compete at all:</b> Alameda (94501) or Albany (94706). Rents are about $2.8k, up only 5–7%, with safe streets and ferry or BART into SF.</li>
</ul></div>

<h2>4. Long term: where to own</h2>
<p>The <b>owner QoL score</b> weights schools 25%, safety 25%, commute 25%, walkability 15% and peer fit 10%. The hybrid version drops commute to 10% for a 2–3 day office week. Schools are CAASPP 2025 (all grades, ELA + math, % meeting or exceeding standard), averaging the ZIP's schools with its dominant district; the state average is {p.school_pct_state_avg.iloc[0]:.0f}%. <b>AI-heat</b> is the average percentile of 12-month rent growth, 12-month value growth and computer/math-worker share; high means you're competing with tech money. The table shows ZIPs whose typical single-family home is within about 10% of the comfortable budget ({money(budget)} with $400k down).</p>
{own_tbl}
<div class="card pick"><h3 style="margin-top:0">Reading the table</h3><ul>
<li><b>SF ZIPs score well on QoL, but they're where the bidding is.</b> Glen Park, the Sunset, Outer Richmond and West Portal values are up about 18–22% in a year (+20–23% over 3 years, nearly all of it recent). If the AI liquidity cycle cools, that's where prices give back first. Also, SFUSD assigns schools by lottery, not by address, so SF's school scores are less tied to where you buy.</li>
<li><b>Lamorinda (Orinda / Lafayette / Moraga)</b> is the clearest long-term buy: schools in the top 10% of Bay ZIPs, violent crime in the lowest 10%, values flat over 3 years (no AI premium yet). The Orinda and Lafayette BART stations are a 28–33 minute ride to Montgomery St (about 55–60 minutes door-to-door). The trade-off is quieter, more suburban living and hot summers.</li>
<li><b>Albany</b> is the value pick: $1.4M typical, strong schools, walkable Solano Ave, next to Berkeley, BART at North Berkeley and El Cerrito Plaza.</li>
<li><b>Marin (Mill Valley, Corte Madera, Larkspur)</b> scores top on schools and safety, with a 60–70 minute ferry-or-drive commute. It's best if you're hybrid. Watch out: rents in the two ferry towns, Tiburon/Belvedere and Larkspur, are up 27–29% in a year, the only non-SF ZIPs at SF levels. That suggests AI money is starting to spill along the ferry lines.</li>
<li><b>Peninsula (Belmont, San Carlos, Burlingame)</b> has schools around 80% meeting standards and low crime, with Caltrain to 4th & King. Foster City is very safe, but its schools are weaker (62%). It makes most sense if your work or your wife's job is down the Peninsula. Palo Alto and Los Altos are out of budget ($3.6–4.8M).</li>
</ul></div>

<h2>5. Methods, sources and limits</h2>
<ul class="note">
<li><b>Rents & values:</b> Zillow Research ZORI (all homes, smoothed, typical asking rent) and ZHVI (mid-tier, all homes and single-family), ZIP level, {last_m}/{zl}. ZORI is a <i>typical</i> listing; a nicer 2BR will run 20–40% above it.</li>
<li><b>Demographics:</b> Census ACS 2020–2024 5-year summary files (B01001, B01003, B08301, B11005, B15003, B19001, B19013, B25003, B25064, C24010) by ZCTA.</li>
<li><b>Commute:</b> modeled door-to-door AM-peak time to {WORK_LABEL}, taking the best of four options. (1) BART: median 7:00–9:30 ride from the current BART GTFS feed, plus half the headway, access by walking or a short drive to one of the nearest stations, and an 8-minute walk from Montgomery. (2) Caltrain and ferry: fastest timetable times, entered by hand because their feeds weren't reachable from this sandbox. (3) Driving outside SF at peak speeds, plus parking. (4) Muni/bike within SF. Real door-to-door times vary ±10 minutes.</li>
<li><b>Crime:</b> CA DOJ OpenJustice Crimes & Clearances 2024 per jurisdiction, divided by ACS place population. SF ZIPs use SFPD incidents (Dec 2025–Nov 2026, data.sf.gov) mapped to 2020 ZCTA polygons and scaled to the DOJ rate.</li>
<li><b>Schools:</b> CAASPP 2025 Smarter Balanced research files (all students).</li>
<li>Not modeled: weather and fog (west SF is cool and foggy all summer; Lamorinda is hot and sunny), noise, parks, restaurants and nightlife beyond what density and walk share capture, fire-hazard and insurance cost in the hills, and your wife's commute.</li>
<li>Every number on this page is reproducible from <code>build_panel.py → analyze.py → report.py</code>; the full ZIP tables are in <code>out/*.csv</code>.</li>
</ul>
</main></body></html>"""
open(f"{OUT}/report.html", "w").write(doc)
print("ok", len(doc))

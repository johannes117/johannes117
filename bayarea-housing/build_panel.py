"""Build a ZIP-level Bay Area panel from public datasets.

Inputs (downloaded to DATA dir):
  Zillow Research  : ZORI (typical asking rent), ZHVI all-homes + single-family (mid tier)
  Census ACS 2024 5-yr summary file tables by ZCTA (+ place-level population)
  Census 2020 ZCTA cartographic boundaries + 2023 ZCTA gazetteer (land area / centroids)
  BART GTFS (Aug 2026 - Jan 2027 schedule)
  SFPD incident reports, Dec 2025 - Nov 2026 (data.sf.gov wg3w-h783)
  CA DOJ OpenJustice Crimes & Clearances 2024 (by police jurisdiction)
  CAASPP 2025 Smarter Balanced results (ELA + Math, all students)
"""
import sys, math, json
import numpy as np, pandas as pd, geopandas as gpd

DATA = sys.argv[1]
OUT = sys.argv[2]
HH = json.load(open("household.json"))  # local, git-ignored: incomes + work location
HQ = (HH["work_lat"], HH["work_lon"])  # assumed work site
COUNTIES = ["San Francisco County", "San Mateo County", "Santa Clara County",
            "Alameda County", "Contra Costa County", "Marin County"]


def hav(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1; dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

# ---------------------------------------------------------------- Zillow
zori = pd.read_csv(f"{DATA}/zori_zip.csv", dtype={"RegionName": str})
zori = zori[zori.State.eq("CA") & zori.CountyName.isin(COUNTIES)]
dcols = [c for c in zori.columns if c[:2] == "20"]
last = dcols[-1]


def at(df, col):
    return df[col] if col in df else np.nan

panel = zori[["RegionName", "City", "CountyName"]].rename(columns={"RegionName": "zip", "City": "city", "CountyName": "county"}).copy()
panel["rent_now"] = zori[last].values
panel["rent_1y_ago"] = zori["2025-10-31"].values
panel["rent_2y_ago"] = zori["2024-10-31"].values
panel["rent_2019"] = zori["2019-10-31"].values
panel["rent_low_2021_2023"] = zori[[c for c in dcols if "2021-01" <= c <= "2023-12"]].min(axis=1).values
panel = panel.set_index("zip")
panel["rent_last_month"] = last

for name, fn in [("zhvi", "zhvi_zip.csv"), ("zhvi_sfr", "zhvi_sfr_zip.csv")]:
    z = pd.read_csv(f"{DATA}/{fn}", dtype={"RegionName": str})
    z = z[z.State.eq("CA") & z.CountyName.isin(COUNTIES)].set_index("RegionName")
    zl = [c for c in z.columns if c[:2] == "20"][-1]
    # keep all Bay ZIPs with home values even if no rent index
    for zp in z.index.difference(panel.index):
        panel.loc[zp, ["city", "county"]] = z.loc[zp, ["City", "CountyName"]].values
    panel[f"{name}_now"] = z[zl]
    panel[f"{name}_1y_ago"] = z[f"{int(zl[:4]) - 1}{zl[4:]}"] if f"{int(zl[:4]) - 1}{zl[4:]}" in z else np.nan
    panel[f"{name}_3y_ago"] = z[f"{int(zl[:4]) - 3}{zl[4:]}"] if f"{int(zl[:4]) - 3}{zl[4:]}" in z else np.nan
    panel[f"{name}_peak_2022"] = z[[c for c in z.columns if c.startswith("2022")]].max(axis=1)
    panel[f"{name}_last_month"] = zl

panel["rent_yoy"] = panel.rent_now / panel.rent_1y_ago - 1
panel["rent_2y"] = panel.rent_now / panel.rent_2y_ago - 1
panel["rent_vs_2019"] = panel.rent_now / panel.rent_2019 - 1
panel["zhvi_yoy"] = panel.zhvi_now / panel.zhvi_1y_ago - 1
panel["zhvi_sfr_yoy"] = panel.zhvi_sfr_now / panel.zhvi_sfr_1y_ago - 1
panel["zhvi_3y"] = panel.zhvi_now / panel.zhvi_3y_ago - 1

# ---------------------------------------------------------------- Geography
gaz = pd.read_csv(f"{DATA}/2023_Gaz_zcta_national.txt", sep="\t", dtype={"GEOID": str})
gaz.columns = [c.strip() for c in gaz.columns]
gaz = gaz.set_index("GEOID")
panel = panel.join(gaz[["ALAND_SQMI", "INTPTLAT", "INTPTLONG"]].rename(columns={"ALAND_SQMI": "land_sqmi", "INTPTLAT": "lat", "INTPTLONG": "lon"}))
panel = panel[panel.lat.notna()]
panel["miles_to_hq"] = hav(panel.lat, panel.lon, *HQ)

# ---------------------------------------------------------------- ACS
def acs(table, cols):
    d = pd.read_csv(f"{DATA}/acs/{table}.dat", sep="|", dtype=str, usecols=["GEO_ID"] + cols)
    d = d[d.GEO_ID.str.startswith("860Z200US")]
    d["zip"] = d.GEO_ID.str[-5:]
    d = d.set_index("zip")[cols].apply(pd.to_numeric, errors="coerce")
    return d.reindex(panel.index)

pop = acs("b01003", ["B01003_E001"])["B01003_E001"]
panel["pop"] = pop
panel["density"] = panel["pop"] / panel.land_sqmi
panel["med_hh_income"] = acs("b19013", ["B19013_E001"])["B19013_E001"]
panel["acs_med_rent"] = acs("b25064", ["B25064_E001"])["B25064_E001"]
a = acs("b01001", ["B01001_E001", "B01001_E011", "B01001_E012", "B01001_E013", "B01001_E035", "B01001_E036", "B01001_E037"])
panel["share_25_39"] = a.iloc[:, 1:].sum(axis=1) / a.B01001_E001
e = acs("b15003", ["B15003_E001", "B15003_E022", "B15003_E023", "B15003_E024", "B15003_E025"])
panel["share_ba_plus"] = e.iloc[:, 1:].sum(axis=1) / e.B15003_E001
panel["share_grad"] = e.iloc[:, 2:].sum(axis=1) / e.B15003_E001
t = acs("b08301", ["B08301_E001", "B08301_E010", "B08301_E018", "B08301_E019", "B08301_E021"])
commuters = t.B08301_E001 - t.B08301_E021
panel["share_transit"] = t.B08301_E010 / commuters
panel["share_walk_bike"] = (t.B08301_E018 + t.B08301_E019) / commuters
panel["share_wfh"] = t.B08301_E021 / t.B08301_E001
o = acs("c24010", ["C24010_E001", "C24010_E008", "C24010_E044"])
panel["share_computer_math"] = (o.C24010_E008 + o.C24010_E044) / o.C24010_E001
h = acs("b11005", ["B11005_E001", "B11005_E002"])
panel["share_hh_kids"] = h.B11005_E002 / h.B11005_E001
i = acs("b19001", ["B19001_E001", "B19001_E017"])
panel["share_hh_200k"] = i.B19001_E017 / i.B19001_E001
r = acs("b25003", ["B25003_E001", "B25003_E003"])
panel["share_renter"] = r.B25003_E003 / r.B25003_E001

panel = panel[panel["pop"] >= 2000]  # drop industrial / PO-box ZCTAs

# ---------------------------------------------------------------- Commute model
stops = pd.read_csv(f"{DATA}/bart/stops.txt")
st = pd.read_csv(f"{DATA}/bart/stop_times.txt")
trips = pd.read_csv(f"{DATA}/bart/trips.txt")
cal = pd.read_csv(f"{DATA}/bart/calendar.txt")
wk = cal[cal.monday.eq(1) & cal.end_date.ge(20270101)].service_id
trips = trips[trips.service_id.isin(wk) & ~trips.route_id.astype(str).str.startswith("BB")]
plat = stops[stops.location_type.eq(0)].set_index("stop_id").parent_station
st = st[st.trip_id.isin(trips.trip_id)].copy()
st["station"] = st.stop_id.map(plat)
st["t"] = st.departure_time.str.split(":").apply(lambda x: int(x[0]) * 60 + int(x[1]))
mont = st[st.station.eq("MONT")][["trip_id", "t", "stop_sequence"]].rename(columns={"t": "t_m", "stop_sequence": "seq_m"})
j = st.merge(mont, on="trip_id")
j = j[(j.stop_sequence < j.seq_m) & j.t.between(7 * 60, 9 * 60 + 30)]
j["ride"] = j.t_m - j.t
bart_ride = j.groupby("station").ride.median()
# headway at each station toward Montgomery during the peak
hw = j.groupby("station").t.apply(lambda s: np.median(np.diff(np.sort(s.unique()))) if s.nunique() > 2 else 15)
parents = stops[stops.location_type.eq(1)].set_index("stop_id")
bart_ride["MONT"] = 0; hw["MONT"] = 4
bart = pd.DataFrame({"lat": parents.stop_lat, "lon": parents.stop_lon, "name": parents.stop_name}).join(bart_ride, how="inner").join(hw.rename("headway"))
bart["wait"] = bart.headway / 2
bart["egress"] = 8  # Montgomery St station -> SoMa work site (~0.45 mi walk)
bart = bart.dropna(subset=["ride"])

# Caltrain: fastest scheduled peak (AM) ride to 4th & King, from the published weekday timetable
# (manual entry: Caltrain's GTFS host is not reachable from this sandbox). Egress 4th&King -> SoMa work site ~ 0.8 mi.
caltrain = pd.DataFrame([
    ("SF 4th & King", 37.7766, -122.3947, 0), ("22nd St", 37.7574, -122.3924, 5), ("Bayshore", 37.7092, -122.4014, 10),
    ("South SF", 37.6576, -122.4056, 16), ("San Bruno", 37.6301, -122.4111, 20), ("Millbrae", 37.5998, -122.3866, 22),
    ("Burlingame", 37.5791, -122.3450, 27), ("San Mateo", 37.5679, -122.3238, 28), ("Hayward Park", 37.5526, -122.3091, 33),
    ("Hillsdale", 37.5378, -122.2975, 28), ("Belmont", 37.5209, -122.2758, 36), ("San Carlos", 37.5076, -122.2600, 38),
    ("Redwood City", 37.4854, -122.2319, 33), ("Menlo Park", 37.4545, -122.1823, 40), ("Palo Alto", 37.4434, -122.1649, 38),
    ("California Ave", 37.4290, -122.1419, 46), ("San Antonio", 37.4071, -122.1072, 50), ("Mountain View", 37.3943, -122.0764, 46),
    ("Sunnyvale", 37.3784, -122.0308, 52), ("Lawrence", 37.3705, -121.9972, 58), ("Santa Clara", 37.3532, -121.9366, 60),
    ("San Jose Diridon", 37.3297, -121.9025, 62)], columns=["name", "lat", "lon", "ride"])
caltrain["wait"] = 8; caltrain["egress"] = 15
# Ferries to the Ferry Building (manual entry from SF Bay Ferry / Golden Gate Ferry timetables); egress ~0.9 mi walk.
ferry = pd.DataFrame([
    ("Larkspur ferry", 37.9456, -122.5089, 30), ("Sausalito ferry", 37.8595, -122.4776, 30), ("Tiburon ferry", 37.8727, -122.4562, 25),
    ("Oakland ferry", 37.7950, -122.2795, 25), ("Alameda Main St ferry", 37.7906, -122.2944, 20),
    ("Alameda Seaplane ferry", 37.7787, -122.2945, 20), ("Richmond ferry", 37.9152, -122.3584, 35)], columns=["name", "lat", "lon", "ride"])
ferry["wait"] = 10; ferry["egress"] = 16


def access_min(d_crow):
    d = 1.3 * d_crow  # crow-fly -> network distance
    walk = d / 3.0 * 60
    drive = 5 + d / 20 * 60 + 5  # drive/bike to station + park
    return np.where(d <= 0.9, walk, np.minimum(walk, drive))


def best_rail(lat, lon, sys_df):
    d = hav(lat, lon, sys_df.lat.values, sys_df.lon.values)
    tot = access_min(d) + sys_df.wait.values + sys_df.ride.values + sys_df.egress.values
    # people use one of their nearest stations, not a far one with a shorter ride
    tot = np.where(d <= d.min() + 1.0, tot, np.inf)
    k = int(np.argmin(tot))
    return tot[k], sys_df.name.values[k]


rows = []
for z, p in panel.iterrows():
    b = best_rail(p.lat, p.lon, bart); c = best_rail(p.lat, p.lon, caltrain); f = best_rail(p.lat, p.lon, ferry)
    d = 1.3 * p.miles_to_hq
    if p.county == "San Francisco County":
        drive = np.inf  # driving + parking downtown isn't a realistic daily option from inside SF
        local = 10 + d / 9 * 60  # Muni / bike in the city
    else:
        drive = 20 + min(d, 5) / 15 * 60 + max(d - 5, 0) / 28 * 60  # peak-hour speeds incl. bridge/101 congestion; 20 = parking + walk
        local = np.inf
    opts = {"BART (" + b[1] + ")": b[0], "Caltrain (" + c[1] + ")": c[0], "Ferry (" + f[1] + ")": f[0],
            "Drive": drive, "Muni/bike": local}
    mode = min(opts, key=opts.get)
    rows.append((z, opts[mode], mode, drive, min(b[0], c[0], f[0], local)))
cm = pd.DataFrame(rows, columns=["zip", "commute_min", "commute_mode", "drive_min", "transit_min"]).set_index("zip")
panel = panel.join(cm)

# ---------------------------------------------------------------- Crime
oj = pd.read_csv(f"{DATA}/oj_crime.csv", low_memory=False)
oj = oj[oj.Year.eq(2024)].set_index("NCICCode")
geos = pd.read_csv(f"{DATA}/geos.txt", sep="|", dtype=str, usecols=["SUMLEVEL", "STATE", "GEO_ID", "NAME"])
places = geos[geos.SUMLEVEL.eq("160") & geos.STATE.eq("06")].copy()
places["city"] = places.NAME.str.replace(r" (city|town|CDP), California$", "", regex=True)
ppop = pd.read_csv(f"{DATA}/acs/b01003.dat", sep="|", dtype=str).set_index("GEO_ID").B01003_E001.astype(float)
places["pop"] = places.GEO_ID.map(ppop)
places = places.sort_values("pop", ascending=False).drop_duplicates("city").set_index("city")  # same-name CDPs elsewhere in CA
city_rates = pd.DataFrame({"violent": oj.Violent_sum, "property": oj.Property_sum}).join(places["pop"], how="inner")
city_rates["violent_per_1k"] = city_rates.violent / city_rates["pop"] * 1000
city_rates["property_per_1k"] = city_rates.property / city_rates["pop"] * 1000
city_rates.to_csv(f"{OUT}/city_crime_rates_2024.csv")

# Zillow labels 94611 (Montclair / Piedmont Ave, mostly Oakland) and 94610 by the enclave city; use the city that polices most of the ZIP
panel.loc[panel.index.isin(["94611", "94610"]), "city"] = "Oakland"
panel["violent_per_1k"] = panel.city.map(city_rates.violent_per_1k)
panel["property_per_1k"] = panel.city.map(city_rates.property_per_1k)
panel["crime_source"] = np.where(panel.violent_per_1k.notna(), "CA DOJ 2024, city-wide", None)

# San Francisco: allocate the city-wide DOJ rate across ZIPs using SFPD incident locations
sfpts = pd.read_csv(f"{DATA}/sf_crime_pts.csv").dropna(subset=["latitude", "longitude"])
VIOLENT = {"Assault", "Robbery", "Homicide", "Rape"}
PROPERTY = {"Burglary", "Larceny Theft", "Motor Vehicle Theft", "Motor Vehicle Theft?", "Arson"}
sfpts = sfpts[sfpts.incident_category.isin(VIOLENT | PROPERTY)]
shp = gpd.read_file(f"/vsizip/{DATA}/cb_zcta.zip").to_crs(4326)
shp = shp[shp.ZCTA5CE20.isin(panel.index)][["ZCTA5CE20", "geometry"]]
pts = gpd.GeoDataFrame(sfpts, geometry=gpd.points_from_xy(sfpts.longitude, sfpts.latitude), crs=4326)
pj = gpd.sjoin(pts, shp, predicate="within")
pj["kind"] = np.where(pj.incident_category.isin(VIOLENT), "v", "p")
cnt = pj.groupby(["ZCTA5CE20", "kind"]).size().unstack(fill_value=0)
sfz = panel[panel.county.eq("San Francisco County")].index
cnt = cnt.reindex(sfz).fillna(0)
sfpop = panel.loc[sfz, "pop"]
# SF's 2024 DOJ city-wide rates anchor the scale; incidents per resident set relative levels
sf_v, sf_p = city_rates.loc["San Francisco", ["violent_per_1k", "property_per_1k"]]
v_pc = cnt.v / sfpop; p_pc = cnt.p / sfpop
panel.loc[sfz, "violent_per_1k"] = (sf_v * v_pc / (cnt.v.sum() / sfpop.sum())).values
panel.loc[sfz, "property_per_1k"] = (sf_p * p_pc / (cnt.p.sum() / sfpop.sum())).values
panel.loc[sfz, "crime_source"] = "SFPD incidents Dec25-Nov26, scaled to DOJ"
panel["sf_incidents_12m"] = cnt.sum(axis=1).reindex(panel.index)

# Unincorporated areas: use the county sheriff's rate per unincorporated resident is not available; fall back to
# the median rate of incorporated cities in the same county (flagged).
miss = panel.violent_per_1k.isna()
for col in ["violent_per_1k", "property_per_1k"]:
    panel.loc[miss, col] = panel[~miss].groupby("county")[col].median().reindex(panel.loc[miss, "county"]).values
panel.loc[miss, "crime_source"] = "imputed (county median; unincorporated)"

# ---------------------------------------------------------------- Schools
ent = pd.read_csv(f"{DATA}/caaspp/sb_ca2025entities_csv.txt", sep="^", dtype=str, encoding="latin1")
res = pd.read_csv(f"{DATA}/caaspp/sb_ca2025_1_csv_v1.txt", sep="^", dtype=str, encoding="latin1",
                  usecols=["County Code", "District Code", "School Code", "Type ID", "Test ID", "Student Group ID", "Grade",
                           "Total Students Tested with Scores", "Percentage Standard Met and Above"])
res = res[res["Student Group ID"].eq("1") & res.Grade.eq("13") & res["Test ID"].isin(["1", "2"])]
res["n"] = pd.to_numeric(res["Total Students Tested with Scores"], errors="coerce")
res["pct"] = pd.to_numeric(res["Percentage Standard Met and Above"], errors="coerce")
res = res.dropna(subset=["n", "pct"])
res["w"] = res.n * res.pct
key = ["County Code", "District Code", "School Code"]
sch = res[res["Type ID"].eq("7")].groupby(key)[["w", "n"]].sum()
sch["pct"] = sch.w / sch.n
dist = res[res["Type ID"].eq("6")].groupby(["County Code", "District Code"])[["w", "n"]].sum()
dist["pct"] = dist.w / dist.n
ent7 = ent[ent["Type ID"].eq("7")].set_index(key)
sch = sch.join(ent7[["Zip Code", "District Name"]])
sch["zip"] = sch["Zip Code"].str[:5]
sch = sch.reset_index()
zip_school = sch.groupby("zip").apply(lambda g: pd.Series({"school_pct_zip": (g.w.sum() / g.n.sum()), "n_schools": len(g)}))
# dominant district in each ZIP (by tested students), and that district's overall score
dom = sch.sort_values("n").groupby("zip").tail(1).set_index("zip")
dname = ent[ent["Type ID"].eq("6")].set_index(["County Code", "District Code"])["District Name"]
dom["district"] = [dname.get((c, d)) for c, d in zip(dom["County Code"], dom["District Code"])]
dom["district_pct"] = [dist.pct.get((c, d)) for c, d in zip(dom["County Code"], dom["District Code"])]
panel = panel.join(zip_school).join(dom[["district", "district_pct"]])
panel["school_pct"] = panel[["school_pct_zip", "district_pct"]].mean(axis=1)
# ZIPs with no tested schools: nearest ZIP that has one
has = panel.school_pct.notna()
for z in panel.index[~has]:
    d = hav(panel.at[z, "lat"], panel.at[z, "lon"], panel.loc[has, "lat"], panel.loc[has, "lon"])
    nz = d.idxmin()
    panel.loc[z, ["school_pct", "district"]] = panel.loc[nz, ["school_pct", "district"]].values
state_pct = dist.w.sum() / dist.n.sum()
panel["school_pct_state_avg"] = state_pct

panel.index.name = "zip"
panel.to_csv(f"{OUT}/bay_area_zip_panel.csv")
print(panel.shape, "rent month", last)
print(panel[["city", "rent_now", "commute_min", "commute_mode", "violent_per_1k", "property_per_1k", "school_pct"]].sort_values("commute_min").head(25).to_string())

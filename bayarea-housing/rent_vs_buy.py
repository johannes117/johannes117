"""Rent vs buy for the household, using ZIP-level Zillow prices/rents and the household's tax brackets.

Owner costs: mortgage interest, property tax (Prop 13: 1.18% of price, +2%/yr), insurance, maintenance,
buying/selling costs, opportunity cost of cash. Tax: federal + CA itemizing vs standard deduction,
2026 rules (mortgage interest on first $750k federal / $1M CA; SALT cap $40,400 phased down to $10k
above $505k MAGI). Renter invests the down payment + any monthly savings.
"""
import json
import numpy as np, pandas as pd

HH = json.load(open("household.json"))
m = pd.read_pickle("out/model.pkl"); p = m["p"]
GROSS = HH["income_1"] + HH["income_2"]

def bt(x, br):
    t, lo = 0.0, 0.0
    for hi, r in br:
        if x > lo: t += (min(x, hi) - lo) * r
        lo = hi
    return t
FED = [(24_800, .10), (100_800, .12), (211_400, .22), (403_550, .24), (512_450, .32), (768_700, .35), (1e12, .37)]
CA = [(22_158, .01), (52_528, .02), (82_904, .04), (115_084, .06), (145_448, .08), (742_958, .093), (891_542, .103), (1_485_906, .113), (1e12, .123)]
FED_STD, CA_STD = 32_200, 11_400
salt_cap = max(10_000, 40_400 - 0.30 * max(GROSS - 505_000, 0))

def tax_saving(interest, loan, prop_tax):
    ca_tax = bt(GROSS - CA_STD, CA)
    fed_item = min(salt_cap, ca_tax + prop_tax) + interest * min(1, 750_000 / loan)
    fed_save = bt(GROSS - FED_STD, FED) - bt(GROSS - max(FED_STD, fed_item), FED)
    ca_item = prop_tax + interest * min(1, 1_000_000 / loan)
    ca_save = ca_tax - bt(GROSS - max(CA_STD, ca_item), CA)
    return fed_save + ca_save, fed_save, ca_save

def simulate(price, rent0, years=7, down_pct=0.20, rate=0.0625, appr=0.03, rent_g=0.03, inv_ret=0.06,
             ins=0.0035, maint=0.01, buy_cost=0.01, sell_cost=0.06):
    loan = price * (1 - down_pct); r = rate / 12; n = 360
    pmt = loan * r / (1 - (1 + r) ** -n)
    renter = price * (down_pct + buy_cost)   # renter invests what the buyer put in on day 1
    bal, value, rent, ptax = loan, price, rent0, price * 0.0118
    out = {"pmt": pmt}
    for y in range(1, years + 1):
        interest = 0.0
        for _ in range(12):
            i = bal * r; interest += i; bal -= pmt - i
        save, fs, cs = tax_saving(interest, loan, ptax)
        own_cash = pmt * 12 + ptax + price * ins * (1 + appr) ** (y - 1) + value * maint - save
        rent_cash = rent * 12
        if y == 1:
            out.update(y1_interest=interest, y1_tax_saving=save, y1_fed=fs, y1_ca=cs, y1_own_cash=own_cash, y1_rent=rent_cash,
                       y1_principal=pmt * 12 - interest)
        # renter invests the difference (or draws it if renting costs more); after-tax return
        renter = renter * (1 + inv_ret) + (own_cash - rent_cash)
        value *= 1 + appr; rent *= 1 + rent_g; ptax *= 1.02
    gain = value - price
    cg_tax = max(0, gain - 500_000) * (0.238 + 0.093)  # Sec. 121 excludes $500k MFJ
    owner = value * (1 - sell_cost) - bal - cg_tax
    out.update(owner_wealth=owner, renter_wealth=renter, buy_minus_rent=owner - renter)
    return out

def breakeven(price, rent0, **kw):
    lo, hi = -0.05, 0.15
    for _ in range(50):
        mid = (lo + hi) / 2
        if simulate(price, rent0, appr=mid, **kw)["buy_minus_rent"] > 0: hi = mid
        else: lo = mid
    return hi

ZIPS = ["94131", "94122", "94116", "94549", "94563", "94002", "94706", "94107"]
# Zillow's ZIP rent index is dominated by apartments, so price a comparable house's rent from the
# metro single-family price-to-rent ratio (Zillow metro ZHVI-SFR / metro ZORI-SFR, Oct 2026):
# SF metro 1.219M / (4,190 x 12) = 24.2;  San Jose metro 1.679M / (4,764 x 12) = 29.4.
rows = []
for ptr in (24.2, 29.4):
    for z in ZIPS:
        r = p.loc[z]; price = r.zhvi_sfr_now; rent_house = price / ptr / 12
        s0, s3, s5 = (simulate(price, rent_house, appr=a) for a in (0.0, 0.03, 0.05))
        s3_4 = simulate(price, rent_house, appr=0.03, years=4); s3_10 = simulate(price, rent_house, appr=0.03, years=10)
        rows.append(dict(ptr=ptr, zip=z, label=r.label, price=price, house_rent_m=rent_house, own_cash_m=s3["y1_own_cash"] / 12,
                         principal_m=s3["y1_principal"] / 12, tax_saving_y1=s3["y1_tax_saving"],
                         bvr_4y_3pct=s3_4["buy_minus_rent"], bvr_7y_0pct=s0["buy_minus_rent"], bvr_7y_3pct=s3["buy_minus_rent"],
                         bvr_7y_5pct=s5["buy_minus_rent"], bvr_10y_3pct=s3_10["buy_minus_rent"],
                         breakeven_7y=breakeven(price, rent_house), breakeven_4y=breakeven(price, rent_house, years=4),
                         breakeven_10y=breakeven(price, rent_house, years=10)))
df = pd.DataFrame(rows)
pd.set_option("display.width", 260)
print(f"SALT cap at this income: ${salt_cap:,.0f}")
x = simulate(2_000_000, 2_000_000 / 24.2 / 12)
print("Example $2.0M, 20% down: monthly P&I ${:,.0f}; yr-1 interest ${:,.0f}; tax saving ${:,.0f} (fed ${:,.0f}, CA ${:,.0f})".format(
    x["pmt"], x["y1_interest"], x["y1_tax_saving"], x["y1_fed"], x["y1_ca"]))
print(df.round(3).to_string())
# sensitivity: rate, down payment, investment return (Glen Park-ish $2.1M, PTR 24.2)
P = 2_124_502; Rm = P / 24.2 / 12
for kw in [dict(), dict(rate=0.055), dict(rate=0.07), dict(down_pct=0.35), dict(inv_ret=0.04), dict(inv_ret=0.08), dict(maint=0.005), dict(sell_cost=0.04)]:
    print("sensitivity", kw, "breakeven appreciation 7y:", round(breakeven(P, Rm, **kw) * 100, 1), "%")
df.to_csv("out/rent_vs_buy.csv")

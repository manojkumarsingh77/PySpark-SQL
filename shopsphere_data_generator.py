#!/usr/bin/env python3
"""
ShopSphere Retail - synthetic demo data generator
=================================================

Creates a realistic (but 100% fictional) retail dataset for the
"Advanced Data Handling with Spark SQL" training.

ShopSphere Retail is a fictional chain with 420 stores across India,
selling in-store, online (website) and through a mobile app.

Files produced (in --out folder, default ./shopsphere_data):

    stores.csv                 420 stores (CSV)
    products.parquet           5,000 products (Parquet)
    customers.json             customers, JSON Lines, nested struct + array
    orders.csv                 order lines, CSV  (the "big" fact table)
    orders_parquet/            same orders as Parquet (partitioned by order_month)
    orders_2025_12.json        one month of orders as JSON Lines (e-com export)
    clickstream.json           web/app sessions, nested JSON Lines
                               (struct device, array<struct> events, map utm)
    payment_gateway_logs.csv   gateway logs with a raw JSON string column
    supplier_shipments.xml     inbound supplier shipments (XML)

Intentional "real life" data quality issues are injected so the
training can clean them: duplicate order lines, NULL discounts,
returns stored as negative qty, messy city names, guest checkouts
(NULL customer_id), missing XML fields.

Only needs: numpy, pandas, pyarrow (all pre-installed on Google Colab
and Anaconda).

Usage:
    python shopsphere_data_generator.py                 # medium (~1M order lines)
    python shopsphere_data_generator.py --scale small   # ~200K order lines, fast
    python shopsphere_data_generator.py --scale large   # ~5M order lines
    python shopsphere_data_generator.py --scale xl      # ~20M order lines (big!)
    python shopsphere_data_generator.py --out /content/shopsphere_data --seed 7
"""
import argparse
import json
import os
import time
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

SCALES = {
    #          order_lines  customers  sessions  shipments
    "small":  (200_000,      50_000,    20_000,   1_500),
    "medium": (1_000_000,   150_000,    50_000,   5_000),
    "large":  (5_000_000,   500_000,   200_000,  15_000),
    "xl":     (20_000_000, 1_000_000,  600_000,  40_000),
}

START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-12-31 23:59:59")

# city, state, region, weight (bigger cities get more stores)
CITIES = [
    ("Mumbai", "Maharashtra", "West", 9), ("Pune", "Maharashtra", "West", 5),
    ("Nagpur", "Maharashtra", "West", 2), ("Ahmedabad", "Gujarat", "West", 4),
    ("Surat", "Gujarat", "West", 3), ("Vadodara", "Gujarat", "West", 2),
    ("Goa", "Goa", "West", 1), ("Delhi", "Delhi", "North", 9),
    ("Gurugram", "Haryana", "North", 3), ("Noida", "Uttar Pradesh", "North", 3),
    ("Lucknow", "Uttar Pradesh", "North", 3), ("Kanpur", "Uttar Pradesh", "North", 2),
    ("Jaipur", "Rajasthan", "North", 3), ("Chandigarh", "Chandigarh", "North", 2),
    ("Ludhiana", "Punjab", "North", 2), ("Amritsar", "Punjab", "North", 1),
    ("Dehradun", "Uttarakhand", "North", 1), ("Bengaluru", "Karnataka", "South", 9),
    ("Mysuru", "Karnataka", "South", 2), ("Chennai", "Tamil Nadu", "South", 7),
    ("Coimbatore", "Tamil Nadu", "South", 3), ("Madurai", "Tamil Nadu", "South", 2),
    ("Hyderabad", "Telangana", "South", 7), ("Vijayawada", "Andhra Pradesh", "South", 2),
    ("Visakhapatnam", "Andhra Pradesh", "South", 2), ("Kochi", "Kerala", "South", 3),
    ("Thiruvananthapuram", "Kerala", "South", 2), ("Kolkata", "West Bengal", "East", 7),
    ("Bhubaneswar", "Odisha", "East", 2), ("Patna", "Bihar", "East", 2),
    ("Ranchi", "Jharkhand", "East", 1), ("Guwahati", "Assam", "East", 2),
    ("Siliguri", "West Bengal", "East", 1), ("Bhopal", "Madhya Pradesh", "Central", 2),
    ("Indore", "Madhya Pradesh", "Central", 3), ("Raipur", "Chhattisgarh", "Central", 2),
    ("Jabalpur", "Madhya Pradesh", "Central", 1), ("Nashik", "Maharashtra", "West", 2),
]

STORE_FORMATS = [("Hypermarket", 0.15), ("Supermarket", 0.45),
                 ("Express", 0.30), ("Dark Store", 0.10)]

# category -> (sub categories, brands, mrp range, margin range, popularity)
CATALOG = {
    "Electronics": (["Mobiles", "Laptops", "Headphones", "Smart Watches", "Televisions", "Accessories"],
                    ["Voltix", "Nexora", "Sonique", "Pixelon", "Ampere"], (499, 89999), (0.18, 0.30), 1.0),
    "Grocery": (["Staples", "Snacks", "Beverages", "Dairy", "Spices", "Breakfast"],
                ["Annapurna Fresh", "Desi Basket", "GreenLeaf", "Morning Dew", "Spice Route"], (20, 899), (0.10, 0.25), 3.5),
    "Apparel": (["Men Topwear", "Women Ethnic", "Footwear", "Kids Wear", "Bags", "Winter Wear"],
                ["Urban Loom", "Saffron Thread", "StrideOn", "Kidzo", "Monsoon Label"], (199, 7999), (0.35, 0.60), 1.8),
    "Home": (["Cookware", "Storage", "Decor", "Bedding", "Appliances", "Cleaning"],
                       ["HomeCraft", "Kitchenova", "NestWell", "BrightHome", "Tavaa"], (99, 24999), (0.20, 0.40), 1.4),
    "Beauty": (["Skin Care", "Hair Care", "Makeup", "Fragrance", "Grooming"],
               ["Glowveda", "Kesar & Co", "Velvet Rose", "BeardKing", "Aloe Pure"], (49, 3999), (0.30, 0.55), 1.3),
    "Sports": (["Cricket", "Fitness", "Cycling", "Yoga", "Outdoor"],
               ["PitchPro", "FitFuel", "TrailBlaze", "Zenmat", "Sixer"], (149, 29999), (0.20, 0.40), 0.7),
    "Toys": (["Board Games", "Soft Toys", "Educational", "Remote Control", "Puzzles"],
             ["Playnest", "BrainBox", "Toyland", "Kiddo Labs"], (99, 5999), (0.25, 0.45), 0.6),
    "Books": (["Fiction", "Non Fiction", "Exam Prep", "Children", "Comics"],
              ["Pagecraft", "Inkwell Press", "Bookstall India"], (99, 1499), (0.15, 0.30), 0.6),
}

FIRST_M = ["Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Krishna", "Ishaan", "Rohan",
           "Rahul", "Vikram", "Karthik", "Nikhil", "Siddharth", "Mohammed", "Imran", "Joseph", "Gurpreet", "Tenzin"]
FIRST_F = ["Ananya", "Diya", "Aadhya", "Saanvi", "Myra", "Pari", "Ira", "Meera", "Priya", "Kavya",
           "Neha", "Pooja", "Sneha", "Divya", "Lakshmi", "Fatima", "Ayesha", "Mary", "Harleen", "Bhavna"]
LAST = ["Sharma", "Verma", "Iyer", "Reddy", "Nair", "Patel", "Shah", "Gupta", "Singh", "Kumar",
        "Das", "Banerjee", "Mukherjee", "Rao", "Menon", "Pillai", "Khan", "Fernandes", "Joshi", "Kulkarni",
        "Chatterjee", "Agarwal", "Mehta", "Bose", "Naidu", "Gill", "Sandhu", "Desai", "Chopra", "Malhotra"]

EMAIL_DOMAINS = ["gmail.example", "yahoo.example", "outlook.example", "rediff.example", "shopsphere-corp.example"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------- stores
def make_stores(rng):
    city_idx = np.repeat(np.arange(len(CITIES)), [c[3] for c in CITIES])
    picks = np.concatenate([np.arange(len(CITIES)),  # every city has >= 1 store
                            rng.choice(city_idx, 420 - len(CITIES))])
    rng.shuffle(picks)
    fmts, fw = zip(*STORE_FORMATS)
    rows, per_city = [], {}
    for i, ci in enumerate(picks, start=1):
        city, state, region, _ = CITIES[ci]
        per_city[city] = per_city.get(city, 0) + 1
        fmt = rng.choice(fmts, p=fw)
        open_date = START - pd.Timedelta(days=int(rng.integers(30, 365 * 12)))
        rows.append({
            "store_id": f"ST-{100 + i}",
            "store_name": f"ShopSphere {city} {fmt} #{per_city[city]}",
            "city": city, "state": state, "region": region, "format": fmt,
            "open_date": open_date.strftime("%Y-%m-%d"),
            "sq_ft": int({"Hypermarket": 60000, "Supermarket": 18000, "Express": 4000,
                          "Dark Store": 9000}[fmt] * rng.uniform(0.7, 1.3)),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- products
def make_products(rng, n=5000):
    cats = list(CATALOG)
    pop = np.array([CATALOG[c][4] for c in cats])
    cat_pick = rng.choice(len(cats), n, p=pop / pop.sum())
    rows = []
    for i, ci in enumerate(cat_pick, start=1):
        cat = cats[ci]
        subs, brands, (lo, hi), (mlo, mhi), _ = CATALOG[cat]
        sub = subs[rng.integers(len(subs))]
        brand = brands[rng.integers(len(brands))]
        raw = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        mrp = float(np.ceil(raw / 10) * 10 - 1) if raw > 100 else float(round(raw))  # Indian price points: 499, 1299 ...
        cost = round(mrp * (1 - rng.uniform(mlo, mhi)), 2)
        size = rng.choice(["", " Mini", " Pro", " Max", " Classic", " Plus", " Lite", " 2.0"])
        rows.append({"product_id": f"P-{i:05d}",
                     "product_name": f"{brand} {sub.rstrip('s') if sub.endswith('s') else sub}{size} {rng.integers(100, 999)}",
                     "category": cat, "sub_category": sub, "brand": brand,
                     "mrp": mrp, "cost": cost,
                     "launch_date": (START - pd.Timedelta(days=int(rng.integers(0, 1500)))).date(),
                     "is_private_label": bool(rng.random() < 0.15)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- customers
def make_customers(rng, n, stores):
    city_w = stores.groupby("city").size()
    cities = city_w.index.to_numpy()
    cw = city_w.to_numpy() / city_w.sum()
    city_state = dict(zip(stores.city, stores.state))
    ln = rng.choice(LAST, n)
    city = rng.choice(cities, n, p=cw)
    seg = rng.choice(["Value", "Mainstream", "Premium", "Business"], n, p=[0.35, 0.40, 0.20, 0.05])
    signup = START - pd.to_timedelta(rng.integers(0, 365 * 6, n), unit="D") + \
        pd.to_timedelta(rng.integers(0, 730, n) * (rng.random(n) < 0.3), unit="D")
    points = np.round(rng.gamma(1.3, 900, n)).astype(int)
    tier = np.select([points > 4000, points > 2000, points > 700], ["Platinum", "Gold", "Silver"], "Bronze")
    n_mail = rng.choice([0, 1, 2, 3], n, p=[0.03, 0.70, 0.22, 0.05])
    gender = rng.choice(["F", "M", "Other"], n, p=[0.49, 0.49, 0.02])
    fn = np.where(gender == "F", rng.choice(FIRST_F, n),
                  np.where(gender == "M", rng.choice(FIRST_M, n), rng.choice(FIRST_M + FIRST_F, n)))
    birth_year = rng.integers(1955, 2007, n)

    # messy city strings (real-life CRM data!)
    messy = rng.random(n)
    city_out = np.where(messy < 0.03, np.char.lower(city.astype(str)),
                        np.where(messy < 0.05, np.char.add(np.char.add("  ", city.astype(str)), " "),
                                 np.where(messy < 0.06, np.char.upper(city.astype(str)), city)))
    seg = np.where(rng.random(n) < 0.02, None, seg)

    noise = np.random.default_rng(2024)  # separate stream: messy e-mails without changing the other data
    with_path = []
    for i in range(n):
        first, last = fn[i], ln[i]
        emails = [f"{first.lower()}.{last.lower()}{(i * 7 + k) % 997}@{EMAIL_DOMAINS[(i + k) % len(EMAIL_DOMAINS)]}"
                  for k in range(n_mail[i])]
        r = noise.random()
        if emails and r < 0.05:      # the same inbox typed again in another case, with stray spaces
            emails.append(" " + emails[0].title() + " ")
        elif emails and r < 0.08:    # primary e-mail stored in upper case
            emails[0] = emails[0].upper()
        with_path.append({
            "customer_id": f"C-{100000 + i + 1}",
            "name": f"{first} {last}",
            "gender": gender[i],
            "birth_year": int(birth_year[i]),
            "city": city_out[i],
            "state": city_state[city[i]],
            "segment": seg[i],
            "signup_date": signup[i].strftime("%Y-%m-%d"),
            "loyalty": {"tier": str(tier[i]), "points": int(points[i]),
                        "member_since": signup[i].strftime("%Y-%m-%d")},
            "emails": emails,
            "phone": f"+91-9{rng.integers(100000000, 999999999)}" if rng.random() > 0.05 else None,
            "preferences": {"newsletter": bool(rng.random() < 0.6), "sms": bool(rng.random() < 0.4)},
        })
    return with_path


# ----------------------------------------------------------------- calendar
def day_weights():
    days = pd.date_range(START.normalize(), END.normalize(), freq="D")
    w = np.ones(len(days))
    w[(days.values.astype("datetime64[D]").astype("int64") + 3) % 7 >= 5] *= 1.35                    # weekends
    w *= np.where(days.year == 2025, 1.18, 1.0)              # 18% YoY growth
    festivals = [("2024-11-01", 12, 2.6), ("2025-10-21", 12, 2.6),     # Diwali
                 ("2024-01-26", 3, 1.7), ("2025-01-26", 3, 1.7),       # Republic Day sale
                 ("2024-08-15", 3, 1.7), ("2025-08-15", 3, 1.7),       # Independence Day sale
                 ("2024-12-25", 6, 1.5), ("2025-12-25", 6, 1.5),       # Year end sale
                 ("2024-06-28", 5, 1.4), ("2025-06-28", 5, 1.4)]       # End of season sale
    for d, span, boost in festivals:
        c = pd.Timestamp(d)
        mask = (days >= c - pd.Timedelta(days=span)) & (days <= c + pd.Timedelta(days=2))
        w[mask] *= boost
    return days, w / w.sum()


# ----------------------------------------------------------------- orders
def make_orders(rng, n_lines, stores, products, n_customers):
    n_orders = int(n_lines / 1.85)
    days, dw = day_weights()
    day_idx = rng.choice(len(days), n_orders, p=dw)
    hour_w = np.array([1, 1, 1, 1, 1, 2, 4, 6, 10, 14, 18, 22, 24, 22, 20, 20, 22, 28, 32, 34, 30, 22, 12, 5], float)
    hours = rng.choice(24, n_orders, p=hour_w / hour_w.sum())
    secs = rng.integers(0, 3600, n_orders)
    ts = days[day_idx] + pd.to_timedelta(hours * 3600 + secs, unit="s")

    channel = rng.choice(["STORE", "WEB", "APP"], n_orders, p=[0.58, 0.24, 0.18])
    store_w = stores["sq_ft"].to_numpy() ** 0.9 * rng.lognormal(0, 0.35, len(stores))  # bigger stores sell more; some stores simply perform better
    store_idx = rng.choice(len(stores), n_orders, p=store_w / store_w.sum())
    # heavy-tailed customers: a few loyal customers buy a lot
    cust = np.minimum((rng.pareto(1.2, n_orders) * n_customers / 12).astype(int), n_customers - 1)
    cust = rng.permutation(n_customers)[cust]  # scatter heavy buyers across ids
    guest = (channel == "STORE") & (rng.random(n_orders) < 0.06)

    pay_store = rng.choice(["UPI", "CARD", "CASH", "WALLET"], n_orders, p=[0.48, 0.25, 0.20, 0.07])
    pay_online = rng.choice(["UPI", "CARD", "COD", "WALLET", "NETBANKING"], n_orders, p=[0.45, 0.25, 0.15, 0.08, 0.07])
    pay = np.where(channel == "STORE", pay_store, pay_online)

    basket = np.minimum(rng.geometric(0.52, n_orders), 8)
    lines_order = np.repeat(np.arange(n_orders), basket)
    n_real = len(lines_order)

    # Zipf-like product popularity
    pop = 1.0 / np.arange(1, len(products) + 1) ** 0.9
    pop = rng.permutation(pop) * (products["mrp"].to_numpy() / 500.0) ** -0.6  # expensive items sell less often
    prod_idx = rng.choice(len(products), n_real, p=pop / pop.sum())
    mrp = products["mrp"].to_numpy()[prod_idx]
    cat = products["category"].to_numpy()[prod_idx]

    qty = np.where(cat == "Grocery", rng.integers(1, 7, n_real), np.minimum(rng.geometric(0.75, n_real), 4))
    unit_price = np.round(mrp * rng.uniform(0.88, 1.0, n_real), 2)
    month = ts.month.to_numpy()[lines_order]
    disc_choices = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30])
    disc = disc_choices[rng.choice(6, n_real, p=[0.45, 0.18, 0.17, 0.10, 0.07, 0.03])]
    festive = np.isin(month, [10, 11])
    disc = np.where(festive & (rng.random(n_real) < 0.5), np.maximum(disc, 0.15), disc)

    df = pd.DataFrame({
        "order_id": np.char.add("ORD-", np.char.zfill((lines_order + 1).astype(str), 8)),
        "line_no": (pd.Series(lines_order).groupby(lines_order).cumcount() + 1).to_numpy(),
        "order_ts": ts[lines_order].strftime("%Y-%m-%d %H:%M:%S"),
        "customer_id": np.where(guest[lines_order], None,
                                np.char.add("C-", (cust[lines_order] + 100001).astype(str))),
        "store_id": stores["store_id"].to_numpy()[store_idx][lines_order],
        "product_id": products["product_id"].to_numpy()[prod_idx],
        "qty": qty.astype(int),
        "unit_price": unit_price,
        "discount": disc,
        "payment_mode": pay[lines_order],
        "channel": channel[lines_order],
    })

    # ---- inject realistic data-quality issues --------------------------------
    r = rng.random(len(df))
    df.loc[r < 0.004, "qty"] = -df.loc[r < 0.004, "qty"]            # returns (negative qty)
    df["discount"] = df["discount"].astype(object)
    df.loc[(r >= 0.004) & (r < 0.024), "discount"] = None              # ~2% NULL discount
    df.loc[(r >= 0.024) & (r < 0.029), "payment_mode"] = None          # ~0.5% NULL payment
    df.loc[(r >= 0.029) & (r < 0.0293), "store_id"] = None           # a few NULL store_id
    fut = df.index[(r >= 0.0293) & (r < 0.0294)]                       # a few orders dated in the future
    df.loc[fut, "order_ts"] = "2027-03-15 10:00:00"
    df.loc[(r >= 0.0294) & (r < 0.0296), "qty"] = 0                    # qty = 0 (scanner glitch)
    dups = df.sample(frac=0.002, random_state=int(rng.integers(1e9)))  # ~0.2% duplicate lines
    df = pd.concat([df, dups]).sort_values(["order_ts", "order_id", "line_no"], kind="stable")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------- clickstream
def make_clickstream(rng, n_sessions, products, n_customers):
    pids = products["product_id"].to_numpy()
    prices = products["mrp"].to_numpy()
    days, dw = day_weights()
    day_idx = rng.choice(len(days), n_sessions, p=dw)
    out = []
    campaigns = ["diwali_dhamaka", "republic_day_sale", "monsoon_mania", "eoss_2025", "new_user_offer", "app_only_deal"]
    for i in range(n_sessions):
        start = days[day_idx[i]] + pd.Timedelta(seconds=int(rng.integers(6 * 3600, 24 * 3600)))
        dtype = rng.choice(["mobile", "desktop", "tablet"], p=[0.68, 0.27, 0.05])
        os_ = {"mobile": rng.choice(["Android", "iOS"], p=[0.8, 0.2]),
               "desktop": rng.choice(["Windows", "macOS", "Linux"], p=[0.75, 0.2, 0.05]),
               "tablet": rng.choice(["Android", "iPadOS"])}[dtype]
        t = start
        events = []
        n_views = int(rng.integers(1, 9))
        viewed = rng.choice(len(pids), n_views)
        for v in viewed:
            t += pd.Timedelta(seconds=int(rng.integers(5, 180)))
            events.append({"ts": t.strftime("%Y-%m-%dT%H:%M:%S"), "type": "view",
                           "product_id": pids[v], "price": float(prices[v])})
            if rng.random() < 0.08:
                events.append({"ts": t.strftime("%Y-%m-%dT%H:%M:%S"), "type": "wishlist",
                               "product_id": pids[v], "price": float(prices[v])})
        carted = [v for v in viewed if rng.random() < 0.09]
        for v in carted:
            t += pd.Timedelta(seconds=int(rng.integers(5, 90)))
            events.append({"ts": t.strftime("%Y-%m-%dT%H:%M:%S"), "type": "add_to_cart",
                           "product_id": pids[v], "price": float(prices[v])})
            if rng.random() < 0.1:
                events.append({"ts": t.strftime("%Y-%m-%dT%H:%M:%S"), "type": "remove_from_cart",
                               "product_id": pids[v], "price": float(prices[v])})
        if carted and rng.random() < 0.5:
            t += pd.Timedelta(seconds=int(rng.integers(20, 300)))
            events.append({"ts": t.strftime("%Y-%m-%dT%H:%M:%S"), "type": "checkout",
                           "product_id": None, "price": None})
            if rng.random() < 0.7:
                for v in carted:
                    t += pd.Timedelta(seconds=int(rng.integers(1, 10)))
                    events.append({"ts": t.strftime("%Y-%m-%dT%H:%M:%S"), "type": "purchase",
                                   "product_id": pids[v], "price": float(round(prices[v] * rng.uniform(0.85, 1.0), 2))})
        utm = {}
        src = rng.random()
        if src < 0.35:
            utm = {"source": "google", "medium": "cpc", "campaign": str(rng.choice(campaigns))}
        elif src < 0.55:
            utm = {"source": str(rng.choice(["instagram", "facebook", "youtube"])), "medium": "social",
                   "campaign": str(rng.choice(campaigns)), "content": f"creative_{rng.integers(1, 20)}"}
        elif src < 0.65:
            utm = {"source": "newsletter", "medium": "email", "campaign": str(rng.choice(campaigns))}
        # else: direct traffic -> empty map
        out.append({
            "session_id": f"SES{i + 1:08d}",
            "customer_id": f"C-{100000 + int(rng.integers(1, n_customers + 1))}" if rng.random() > 0.25 else None,
            "session_start": start.strftime("%Y-%m-%dT%H:%M:%S"),
            "device": {"type": dtype, "os": os_, "app_version": f"5.{rng.integers(0, 9)}.{rng.integers(0, 20)}"
                       if dtype != "desktop" else None},
            "geo": {"city": CITIES[rng.integers(len(CITIES))][0], "ip_country": "IN"},
            "events": events,
            "utm": utm,
        })
    return out


# ----------------------------------------------------------------- payment gateway logs
def make_gateway_logs(rng, orders, n=None):
    head = orders[orders["channel"] != "STORE"].drop_duplicates("order_id")
    if n:
        head = head.sample(n=min(n, len(head)), random_state=int(rng.integers(1e9)))
    m = len(head)
    status = rng.choice(["SUCCESS", "FAILED", "PENDING"], m, p=[0.93, 0.05, 0.02])
    err = np.where(status == "FAILED", rng.choice(["INSUFFICIENT_FUNDS", "BANK_TIMEOUT", "OTP_FAILED"], m), None)
    bank = rng.choice(["HDFC", "ICICI", "SBI", "Axis", "Kotak", "Yes"], m)
    rows = []
    for i, (oid, ts, pm) in enumerate(zip(head["order_id"], head["order_ts"], head["payment_mode"])):
        payload = {"gateway": "RazorLite", "status": status[i], "method": pm if isinstance(pm, str) else "UNKNOWN",
                   "bank": bank[i], "latency_ms": int(rng.gamma(2, 180)),
                   "error": None if err[i] is None else {"code": err[i], "retryable": bool(err[i] == "BANK_TIMEOUT")},
                   "risk": {"score": round(float(rng.beta(2, 9)), 3), "flags": (["VELOCITY"] if rng.random() < 0.02 else [])}}
        rows.append({"txn_id": f"TXN{i + 1:09d}", "order_id": oid, "logged_at": ts,
                     "response_json": json.dumps(payload, separators=(",", ":"))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- supplier XML
def write_shipments_xml(rng, path, n, products):
    suppliers = [("SUP001", "Deccan Distributors", "Hyderabad"), ("SUP002", "Ganga Wholesale", "Kanpur"),
                 ("SUP003", "Konkan Traders", "Mumbai"), ("SUP004", "Kaveri Supply Co", "Bengaluru"),
                 ("SUP005", "Brahmaputra Logistics", "Guwahati"), ("SUP006", "Thar Imports", "Jaipur"),
                 ("SUP007", "Coromandel Goods", "Chennai"), ("SUP008", "Narmada Retail Supply", "Indore")]
    warehouses = ["WH-NORTH-DEL", "WH-WEST-BOM", "WH-SOUTH-BLR", "WH-EAST-CCU", "WH-CENT-IDR"]
    pids = products["product_id"].to_numpy()
    cost = products["cost"].to_numpy()
    days = pd.date_range(START, END.normalize(), freq="D")
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<shipments company="ShopSphere Retail" generated="2026-01-01">\n')
        for i in range(n):
            sid, sname, scity = suppliers[rng.integers(len(suppliers))]
            ship_dt = days[rng.integers(len(days))]
            eta = ship_dt + pd.Timedelta(days=int(rng.integers(2, 10)))
            status = rng.choice(["DELIVERED", "IN_TRANSIT", "DELAYED", "CANCELLED"], p=[0.78, 0.1, 0.09, 0.03])
            f.write(f'  <shipment id="SHP{i + 1:07d}" status="{status}">\n')
            f.write(f'    <supplier id="{sid}"><name>{escape(sname)}</name><city>{scity}</city></supplier>\n')
            f.write(f'    <warehouse>{warehouses[rng.integers(len(warehouses))]}</warehouse>\n')
            f.write(f'    <ship_date>{ship_dt.date()}</ship_date>\n')
            if rng.random() > 0.04:  # some shipments miss the ETA (real life!)
                f.write(f'    <expected_date>{eta.date()}</expected_date>\n')
            f.write('    <items>\n')
            for _ in range(int(rng.integers(1, 9))):
                k = rng.integers(len(pids))
                uc = round(float(cost[k]) * rng.uniform(0.95, 1.08), 2)
                f.write(f'      <item sku="{pids[k]}" qty="{int(rng.integers(10, 500))}" cost="{uc}" currency="INR"/>\n')
            f.write('    </items>\n  </shipment>\n')
        f.write('</shipments>\n')


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str))
            f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", choices=SCALES, default="medium")
    ap.add_argument("--out", default="shopsphere_data")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    n_lines, n_cust, n_sess, n_ship = SCALES[a.scale]
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log(f"ShopSphere data generator | scale={a.scale} -> {os.path.abspath(a.out)}")

    stores = make_stores(rng)
    stores.to_csv(os.path.join(a.out, "stores.csv"), index=False)
    log(f"stores.csv            {len(stores):>12,} rows")

    products = make_products(rng)
    products.to_parquet(os.path.join(a.out, "products.parquet"), index=False)
    log(f"products.parquet      {len(products):>12,} rows")

    customers = make_customers(rng, n_cust, stores)
    write_jsonl(os.path.join(a.out, "customers.json"), customers)
    log(f"customers.json        {len(customers):>12,} rows")
    del customers

    orders = make_orders(rng, n_lines, stores, products, n_cust)
    orders.to_csv(os.path.join(a.out, "orders.csv"), index=False)
    with open(os.path.join(a.out, "orders.csv"), "a") as f:      # a few malformed lines from a bad POS upload
        f.write("ORD-99999991,1,2025-07-04 11:20:00,C-100042,ST-101,P-00042,two,199.0,0.1,UPI,STORE\n")
        f.write("ORD-99999992,1,04/07/2025 11:25,C-100043,ST-101,P-00043,1,99.0,0.0,UPI,STORE\n")
        f.write("ORD-99999993;1;2025-07-04 11:30:00;C-100044;ST-101;P-00044;1;59.0;0.0;CASH;STORE\n")
        f.write("#### POS-UPLOAD-ERROR terminal=ST-101-T03 ####\n")
    log(f"orders.csv            {len(orders):>12,} rows")

    pq = orders.copy()
    pq["discount"] = pd.to_numeric(pq["discount"])
    pq["order_month"] = pq["order_ts"].str[:7]
    pq["order_ts"] = pd.to_datetime(pq["order_ts"]).dt.tz_localize("Asia/Kolkata")  # real timestamp type in Parquet
    pq.to_parquet(os.path.join(a.out, "orders_parquet"), partition_cols=["order_month"], index=False,
                  coerce_timestamps="us", allow_truncated_timestamps=True)  # microseconds: readable by every Spark version
    log("orders_parquet/       partitioned by order_month")

    dec = orders[orders["order_ts"].str.startswith("2025-12")]
    with open(os.path.join(a.out, "orders_2025_12.json"), "w") as f:
        dec.to_json(f, orient="records", lines=True)
    log(f"orders_2025_12.json   {len(dec):>12,} rows")

    logs = make_gateway_logs(rng, orders, n=max(20_000, n_lines // 10))
    logs.to_csv(os.path.join(a.out, "payment_gateway_logs.csv"), index=False)
    log(f"payment_gateway_logs  {len(logs):>12,} rows")
    del orders, pq, dec, logs

    clicks = make_clickstream(rng, n_sess, products, n_cust)
    write_jsonl(os.path.join(a.out, "clickstream.json"), clicks)
    log(f"clickstream.json      {len(clicks):>12,} sessions ({sum(len(c['events']) for c in clicks):,} events)")
    del clicks

    write_shipments_xml(rng, os.path.join(a.out, "supplier_shipments.xml"), n_ship, products)
    log(f"supplier_shipments.xml{n_ship:>12,} shipments")

    total = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(a.out) for fn in fns)
    log(f"Done in {time.time() - t0:.0f}s, total size {total / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()

"""
Downloads REAL health facilities and villages near Bangalore from
OpenStreetMap (Overpass API) and writes the two CSVs that
src/referral_network.py uses:

    data/referral/facilities.csv   name,type,tier,lat,lon,source
    data/referral/villages.csv     name,lat,lon,source

Needs internet. Run from the project root:

    python scripts/fetch_osm_facilities.py
    python scripts/fetch_osm_facilities.py --bbox 13.05,77.35,13.45,77.85 --max-villages 40

--bbox is south,west,north,east in degrees. The default covers rural
Bangalore (Devanahalli, Doddaballapur, Hoskote, Nelamangala, Anekal side).

IMPORTANT - check the output before relying on it:
  * OpenStreetMap coverage of rural PHCs is patchy. Open facilities.csv, delete
    rows that are not real PHCs/CHCs/hospitals, and add missing ones by hand
    (cross-check with the Karnataka NHM / HMIS facility list or the Karnataka
    health department directory).
  * Facility type is guessed from the name (PHC / CHC / hospital / eye centre).
    Rows it cannot classify are skipped and printed so you can add them.
"""
import argparse
import csv
import math
import os
import random
import re
import sys
import time
import requests

OVERPASS = "https://overpass-api.de/api/interpreter"
DEFAULT_BBOX = "13.05,77.35,13.45,77.85"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "referral")

PHC_RE = re.compile(r"\b(phc|primary health|health (centre|center)|primary healthcare)\b", re.I)
CHC_RE = re.compile(r"\b(chc|community health|taluk|taluka|general hospital|government hospital)\b", re.I)
EYE_RE = re.compile(r"(eye|netra|nethralaya|ophthalm|retina|vision|sankara|minto)", re.I)
HOSP_RE = re.compile(r"hospital", re.I)


MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]


def overpass(query, tries_per_mirror=3):
    """Free Overpass servers are often overloaded (502/504/429), so retry with
    a growing wait and fall back to other public servers."""
    last = None
    for url in MIRRORS:
        for attempt in range(tries_per_mirror):
            try:
                r = requests.post(url, data={"data": query}, timeout=180,
                                  headers={"User-Agent": "dr-screening-student-project"})
                if r.status_code in (429, 502, 503, 504):
                    raise requests.HTTPError(f"{r.status_code} from {url}")
                r.raise_for_status()
                return r.json()["elements"]
            except (requests.RequestException, ValueError) as e:
                last = e
                wait = 5 * (attempt + 1)
                print(f"  {e} - retrying in {wait}s ...")
                time.sleep(wait)
    sys.exit(f"All Overpass servers failed ({last}). Wait a few minutes and run again, "
             f"or use a smaller --bbox.")


def centre(el):
    if "lat" in el:
        return el["lat"], el["lon"]
    c = el.get("center")
    return (c["lat"], c["lon"]) if c else (None, None)


def classify(name):
    if EYE_RE.search(name) and (HOSP_RE.search(name) or re.search(r"(centre|center|institute|nethralaya)", name, re.I)):
        return "hospital", "specialist"
    if PHC_RE.search(name) and not HOSP_RE.search(name):
        return "phc", ""
    if CHC_RE.search(name):
        return "chc", ""
    if HOSP_RE.search(name):
        return "hospital", "general"
    return None, None


def haversine(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dl = math.radians(b[1] - a[1])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bbox", default=DEFAULT_BBOX, help="south,west,north,east")
    ap.add_argument("--max-villages", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    s, w, n, e = a.bbox.split(",")
    box = f"{s},{w},{n},{e}"

    print("Fetching health facilities ...")
    fac_q = f"""[out:json][timeout:120];
    (nwr["amenity"~"hospital|clinic"]({box}); nwr["healthcare"~"hospital|centre|clinic"]({box}););
    out center tags;"""
    facilities, skipped, seen = [], [], set()
    for el in overpass(fac_q):
        tags = el.get("tags", {})
        name = (tags.get("name:en") or tags.get("name") or "").strip()
        lat, lon = centre(el)
        if not name or lat is None or name.lower() in seen:
            continue
        ftype, tier = classify(name)
        if ftype is None:
            skipped.append(name)
            continue
        seen.add(name.lower())
        facilities.append({"name": name, "type": ftype, "tier": tier, "lat": round(lat, 5),
                           "lon": round(lon, 5), "source": f"osm:{el['type']}/{el['id']}"})

    print("Fetching villages ...")
    vil_q = f'[out:json][timeout:120]; node["place"~"village|hamlet"]["name"]({box}); out;'
    villages, seen_v = [], set()
    for el in overpass(vil_q):
        name = (el["tags"].get("name:en") or el["tags"]["name"]).strip()
        if name.lower() in seen_v:
            continue
        seen_v.add(name.lower())
        villages.append({"name": name, "lat": round(el["lat"], 5), "lon": round(el["lon"], 5), "source": f"osm:node/{el['id']}"})

    prim = [f for f in facilities if f["type"] in ("phc", "chc")]
    if not prim:
        sys.exit("No PHC/CHC found in this area. Widen --bbox or add facilities by hand.")
    # keep villages within 25 km of a PHC, then sample a spread of them
    villages = [v for v in villages if min(haversine((v["lat"], v["lon"]), (p["lat"], p["lon"])) for p in prim) <= 25]
    random.Random(a.seed).shuffle(villages)
    villages = villages[: a.max_villages]

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "facilities.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["name", "type", "tier", "lat", "lon", "source"])
        wr.writeheader(); wr.writerows(facilities)
    with open(os.path.join(OUT_DIR, "villages.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["name", "lat", "lon", "source"])
        wr.writeheader(); wr.writerows(villages)

    cnt = {t: sum(1 for f in facilities if f["type"] == t) for t in ("phc", "chc", "hospital")}
    print(f"\nWrote {len(facilities)} facilities {cnt} and {len(villages)} villages to {OUT_DIR}")
    print(f"Specialist eye centres found: {[f['name'] for f in facilities if f['tier']=='specialist'] or 'NONE - add one by hand'}")
    if skipped:
        print(f"\n{len(skipped)} unclassified clinics skipped (first 15): {skipped[:15]}")
    print("\nNEXT: open both CSVs, delete wrong rows, add missing PHCs/eye hospitals, then restart the backend.")


if __name__ == "__main__":
    main()

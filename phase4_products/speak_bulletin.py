"""OceanWatch -> SeaVoice: speak each fishing-zone code from the Phase 4 bulletin in Tamil and English.

Runs the real SeaVoice boat-side pipeline (decode + CRC, sea state, rules, template, verifier, speakable Tamil)
on the 40-character codes OceanWatch produced, as if the boat were at the zone's landing centre one hour after issue.

Usage: python speak_bulletin.py [outputs/products_results.json]
"""
import sys, json
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
SV = HERE.parents[1] / "seavoice"
sys.path.insert(0, str(SV / "phase4_sea"))
from pipeline import turn                      # noqa: E402
from codec import decode, from_text            # noqa: E402

CENTRES = {"Chennai": (13.08, 80.29), "Nagapattinam": (10.77, 79.84), "Rameswaram": (9.29, 79.31), "Thoothukudi": (8.76, 78.13),
           "Kanyakumari": (8.08, 77.55), "Kochi": (9.97, 76.27), "Mangaluru": (12.87, 74.84), "Ratnagiri": (16.99, 73.30),
           "Mumbai": (18.94, 72.84), "Veraval": (20.90, 70.37), "Visakhapatnam": (17.69, 83.29), "Kakinada": (16.94, 82.25),
           "Paradip": (20.26, 86.67), "Digha": (21.63, 87.53), "Port Blair": (11.67, 92.74), "Colombo": (6.93, 79.84)}

res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else HERE / "outputs" / "products_results.json", encoding="utf-8"))
b = res["bulletin"]
lines = [f"# OceanWatch zones spoken by SeaVoice\n", f"Bulletin period centred {b['period_centre']}; every line below passed the SeaVoice verifier.\n"]
out = []
for i, z in enumerate(b["zones"]):
    code = z["seavoice_code"]; a = decode(from_text(code))
    lat, lon = CENTRES[z["landing_centre"]]
    now = a.issued + timedelta(hours=1)
    rec = {"zone": i + 1, "code": code, "landing_centre": z["landing_centre"]}
    for lang in ("ta", "en"):
        r = turn([code], lang=lang, lat=lat, lon=lon, now=now)
        rec[lang] = dict(level=r["level"], action=r["action"], text=r["text"], speech=r["speech"], path=r["path"])
    out.append(rec)
    lines += [f"\n## Zone {i+1}: {z['landing_centre']}, {z['distance_km']} km {z['direction_from_centre']}, depth {z['depth_m']} m",
              f"\nCode `{code}` (decoded: {a.type}, {a.lat_min}-{a.lat_max} N, {a.lon_min}-{a.lon_max} E, reliability {a.probability}%)\n",
              f"\n- Tamil: {rec['ta']['text']}", f"\n- Tamil (as spoken): {rec['ta']['speech']}", f"\n- English: {rec['en']['text']}\n"]
json.dump(out, open(HERE / "outputs" / "spoken_zones.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
open(HERE / "outputs" / "spoken_zones.md", "w", encoding="utf-8").write("".join(lines))
print("".join(lines))

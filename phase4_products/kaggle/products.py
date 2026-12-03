"""OceanWatch Phase 4 (Products): fishing-zone advisories that know when to stay silent (H4).

Data   NOAA OISST v2.1 daily SST, 0.25 deg, 5S-25N 45E-100E, averaged to MODIS 8-day periods;
       MODIS-Aqua 8-day chlorophyll-a (erdMH1chla8day), 4 km sampled every 3rd pixel and block-averaged to 0.25 deg,
       keeping the real cloud gaps. Jan 2003 - May 2022. Train 2003-2014, calibration 2015-2017, test 2018-2022.
Advisory  INCOIS-style potential fishing zone (PFZ) candidate: within 370 km of the coast (EEZ-like), a strong SST
       front, and either a chlorophyll front within one cell or no colour data (cloud) nearby (SST-only advisory).
Proxy truth  The advisory is "right" if a front (SST or colour) is still within one cell in the NEXT 8-day period.
       This is persistence of the oceanographic feature, not fish catch: no open catch data exists for these coasts.
H4     A reliability model + Learn-then-Test risk control (Angelopoulos et al. 2021) chooses a threshold so that the
       wrong-advisory rate among issued advisories is <= alpha with probability >= 1 - delta. Measure how many wrong
       advisories abstention removes, compared with simple cloud and front-strength rules at the same issue rate,
       and whether the guarantee holds in the cloudy south-west monsoon (Mondrian thresholds per season as the fix).
Products  Bulletin for the last test period: zones, distance and direction from the nearest landing centre,
       SeaVoice 25-byte PFZ codes (40-character text form), map, static HTML dashboard.
"""
import os, io, json, time, struct, base64, urllib.request
from datetime import datetime, timezone, timedelta
import numpy as np, xarray as xr
from scipy.ndimage import binary_dilation, distance_transform_edt, label, uniform_filter
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

QUICK = os.environ.get("OW_QUICK") == "1"
W = os.environ.get("OW_OUT", "/kaggle/working"); os.makedirs(W, exist_ok=True)
TMP = os.environ.get("OW_TMP", "/tmp/ow4"); os.makedirs(TMP, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
RES = {}
save = lambda: json.dump(RES, open(f"{W}/products_results.json", "w"), indent=2, default=float)
Y0, Y1 = (2019, 2020) if QUICK else (2003, 2022)
HOSTS = ["https://coastwatch.pfeg.noaa.gov", "https://upwell.pfeg.noaa.gov"]
SSTQ = ("/erddap/griddap/ncdcOisst21Agg_LonPM180.nc?sst%5B({a}):1:({b})%5D%5B(0.0):1:(0.0)%5D"
        "%5B(-5.0):1:(25.0)%5D%5B(45.0):1:(100.0)%5D")
CHLQ = ("/erddap/griddap/erdMH1chla8day.nc?chlorophyll%5B({a}):1:({b})%5D%5B(25.0):3:(-5.0)%5D%5B(45.0):3:(100.0)%5D")
LAT = np.round(-4.875 + 0.25 * np.arange(120), 3); LON = np.round(45.125 + 0.25 * np.arange(220), 3)


def fetch(q, f):
    for k in range(10):
        try:
            if not os.path.exists(f): urllib.request.urlretrieve(HOSTS[k % 2] + q, f)
            return xr.open_dataset(f)
        except Exception as e:
            log("retry", os.path.basename(f), repr(e)[:100])
            if os.path.exists(f): os.remove(f)
            time.sleep(min(30 * (k + 1), 180))
    raise RuntimeError("download failed " + f)


# ---------------- 1. data: 8-day colour periods + matching SST ----------------
T, SST8, LC, OBS = [], [], [], []
for y in range(Y0, Y1 + 1):
    b = f"{y}-12-31T00:00:00Z" if y < 2022 else "last"
    a0 = "2003-01-05T00:00:00Z" if y == 2003 else f"{y}-01-01T00:00:00Z"     # first MODIS 8-day composite
    c = fetch(CHLQ.format(a=a0, b=b), f"{TMP}/chl{y}.nc")["chlorophyll"]
    if "altitude" in c.dims: c = c.isel(altitude=0)
    c = c.sortby("latitude")
    halves = []
    spans = ((f"{y-1}-12-27", f"{y}-06-30"), (f"{y}-07-01", f"{y}-12-31")) if y < 2022 else ((f"{y-1}-12-27", "2022-06-05"),)
    for a_, b_ in spans:
        s = fetch(SSTQ.format(a=a_ + "T12:00:00Z", b=b_ + "T12:00:00Z"), f"{TMP}/sst{y}_{a_[5:7]}.nc")["sst"].isel(zlev=0)
        halves.append(s.sel(latitude=LAT, longitude=LON, method="nearest", tolerance=0.01))
    s = xr.concat(halves, "time"); st = s.time.values.astype("datetime64[D]"); sv = s.values.astype(np.float32)
    cv = c.values.astype(np.float32)                                   # (t, lat 0.125, lon 0.125)
    ny, nx = cv.shape[1] // 2 * 2, cv.shape[2] // 2 * 2
    blk = cv[:, :ny, :nx].reshape(len(cv), ny // 2, 2, nx // 2, 2)
    with np.errstate(all="ignore"):
        cm = np.nanmean(blk, (2, 4)); of = np.isfinite(blk).mean((2, 4))
    clat = c.latitude.values[:ny].reshape(-1, 2).mean(1); clon = c.longitude.values[:nx].reshape(-1, 2).mean(1)
    iy = np.array([np.argmin(np.abs(clat - la)) for la in LAT]); ix = np.array([np.argmin(np.abs(clon - lo)) for lo in LON])
    cm, of = cm[:, iy][:, :, ix], of[:, iy][:, :, ix]
    for k, t in enumerate(c.time.values.astype("datetime64[D]")):
        win = (st >= t - 4) & (st < t + 4)
        if win.sum() < 4: continue
        with np.errstate(all="ignore"):
            SST8.append(np.nanmean(sv[win], 0))
        ck = cm[k]; LC.append(np.where(ck > 0, np.log10(np.clip(ck, 1e-3, 100)), np.nan)); OBS.append(of[k]); T.append(t)
    log(y, "periods", len(T))
T = np.array(T); SST8 = np.array(SST8); LC = np.array(LC); OBS = np.array(OBS)
K = len(T); YR = T.astype("datetime64[Y]").astype(int) + 1970; MON = T.astype("datetime64[M]").astype(int) % 12 + 1
ocean = np.isfinite(SST8).mean(0) > 0.95
dist_km = distance_transform_edt(ocean) * 27.8
coastal = ocean & (dist_km <= 370)
# bathymetry (ETOPO1 via ERDDAP), mean depth per 0.25 deg cell: spoken in the SeaVoice PFZ message
e = fetch("/erddap/griddap/etopo180.nc?altitude%5B(-5.0):3:(25.0)%5D%5B(45.0):3:(100.0)%5D", f"{TMP}/etopo.nc")["altitude"]
ev = -e.values.astype(float); ev[ev < 0] = 0
biy = np.floor((e.latitude.values - (LAT[0] - 0.125)) / 0.25).astype(int); bix = np.floor((e.longitude.values - (LON[0] - 0.125)) / 0.25).astype(int)
gy_, gx_ = np.meshgrid(biy, bix, indexing="ij"); okb = (gy_ >= 0) & (gy_ < 120) & (gx_ >= 0) & (gx_ < 220)
acc = np.zeros((120, 220)); cnt = np.zeros((120, 220))
np.add.at(acc, (gy_[okb], gx_[okb]), ev[okb]); np.add.at(cnt, (gy_[okb], gx_[okb]), 1)
DEPTH = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
RES["data"] = dict(periods=int(K), first=str(T[0]), last=str(T[-1]), grid=[120, 220], ocean_cells=int(ocean.sum()),
                   coastal_cells=int(coastal.sum()), colour_observed_coastal=float(np.nanmean(OBS[:, coastal])))
log("data", RES["data"]); save()

# ---------------- 2. fronts ----------------
dy = 27.8; dx = 27.8 * np.cos(np.deg2rad(LAT))[:, None]


def gradmag(a):
    gy, gx = np.gradient(a, axis=(1, 2)); return np.hypot(gy / dy, gx / dx) * 100      # per 100 km


GS = gradmag(SST8); GC = gradmag(LC)
if QUICK: TR, CA, TE = T < np.datetime64("2019-07-01"), (T >= np.datetime64("2019-07-01")) & (YR == 2019), YR == 2020
else: TR, CA, TE = YR <= 2014, (YR >= 2015) & (YR <= 2017), YR >= 2018
thrS = np.zeros(13); thrC = np.zeros(13)
for m in range(1, 13):
    sel = TR & (MON == m)
    if not sel.any(): sel = TR                                          # (quick mode only: month absent from train)
    thrS[m] = np.nanpercentile(GS[sel][:, coastal], 90); thrC[m] = np.nanpercentile(GC[sel][:, coastal], 90)
FS = GS > thrS[MON][:, None, None]; FC = np.nan_to_num(GC) > thrC[MON][:, None, None]
st3 = np.ones((1, 3, 3), bool)
OBS3 = uniform_filter(OBS, size=(1, 3, 3), mode="nearest")
ADV = coastal[None] & FS & (binary_dilation(FC, st3) | (OBS3 < 0.3))
TRUTH = np.zeros_like(ADV); TRUTH[:-1] = FS[1:] | FC[1:]               # a front at the SAME cell in the next period
ADV[-1] = False                                                       # no next period to check the last one
# climatology of SST per period-of-year for anomalies (train years)
POY = np.array([min(int((t - t.astype("datetime64[Y]")).astype(int) // 8), 45) for t in T])
CLS = np.stack([np.nanmean(SST8[TR & (POY == p)], 0) if (TR & (POY == p)).any() else np.nanmean(SST8[TR], 0) for p in range(46)])
SSTA = SST8 - CLS[POY]

# ---------------- 3. samples ----------------
kk, yy, xx = np.where(ADV)
prev = np.maximum(kk - 1, 0)
X = np.column_stack([
    GS[kk, yy, xx] / thrS[MON[kk]], np.nan_to_num(GC[kk, yy, xx], nan=-1) / thrC[MON[kk]], OBS[kk, yy, xx], OBS3[kk, yy, xx],
    OBS3[prev, yy, xx], LC[kk, yy, xx], SST8[kk, yy, xx], SSTA[kk, yy, xx], LAT[yy], LON[xx], dist_km[yy, xx],
    np.sin(2 * np.pi * MON[kk] / 12), np.cos(2 * np.pi * MON[kk] / 12),
    binary_dilation(FS, st3)[prev, yy, xx], ADV[prev, yy, xx], GS[kk, yy, xx] - GS[prev, yy, xx],
    binary_dilation(FC, st3)[kk, yy, xx], DEPTH[yy, xx]]).astype(np.float32)
FEAT = ["sst_front_strength", "colour_front_strength", "colour_obs", "colour_obs_3x3", "colour_obs_prev", "log_chl", "sst",
        "sst_anom", "lat", "lon", "dist_coast_km", "month_s", "month_c", "sst_front_prev", "advisory_prev", "sst_grad_change",
        "colour_front_near", "depth_m"]
Y = TRUTH[kk, yy, xx].astype(int)
tr, ca, te = TR[kk], CA[kk], TE[kk]
monsoon = np.isin(MON[kk], [6, 7, 8, 9])
RES["samples"] = dict(n=int(len(Y)), right_rate_all=float(Y.mean()), train=int(tr.sum()), cal=int(ca.sum()), test=int(te.sum()),
                      right_rate_test=float(Y[te].mean()),
                      chance_right_rate_test=float(TRUTH[TE][:, coastal].mean()),   # any coastal cell, advisory or not sst_only_share=float((X[:, 16] == 0).mean()),
                      right_rate_sst_only=float(Y[X[:, 16] == 0].mean()), right_rate_with_colour=float(Y[X[:, 16] == 1].mean()))
log("samples", RES["samples"]); save()

# ---------------- 4. reliability model ----------------
rng = np.random.default_rng(0)
itr = np.where(tr)[0]; itr = rng.choice(itr, min(len(itr), 300000), replace=False)
clf = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=400, l2_regularization=1.0, random_state=0)
clf.fit(X[itr], Y[itr])
P = np.zeros(len(Y), np.float32)
for i in range(0, len(Y), 200000): P[i:i + 200000] = clf.predict_proba(X[i:i + 200000])[:, 1]
from sklearn.metrics import roc_auc_score
RES["model"] = dict(auroc_test=float(roc_auc_score(Y[te], P[te])))
log("model", RES["model"])


def ltt(p, y, alpha, delta=0.05):
    """fixed-sequence Learn-then-Test: lowest threshold whose wrong-rate <= alpha is certified (binomial tail)."""
    chosen = None
    for tau in np.round(np.arange(0.99, -0.001, -0.01), 2):
        iss = p >= tau; n = int(iss.sum())
        if n < 30: continue
        err = int((y[iss] == 0).sum())
        if binom.cdf(err, n, alpha) <= delta: chosen = tau
        else: break
    return chosen


def evaluate(issue, y):
    n = issue.sum(); wrong_all = (y == 0).sum(); right_all = (y == 1).sum()
    return dict(issue_rate=float(issue.mean()), wrong_rate_issued=float((y[issue] == 0).mean()) if n else None,
                wrong_removed=float(1 - (y[issue] == 0).sum() / max(wrong_all, 1)),
                right_kept=float((y[issue] == 1).sum() / max(right_all, 1)))


RES["no_abstention_test"] = dict(wrong_rate=float((Y[te] == 0).mean()))
RES["ltt"] = {}
pk_te = kk[te]
for alpha in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
    tau = ltt(P[ca], Y[ca], alpha)
    if tau is None: RES["ltt"][str(alpha)] = dict(tau=None, note="no threshold certified"); continue
    iss = P[te] >= tau; r = evaluate(iss, Y[te]); r["tau"] = float(tau)
    # period-block bootstrap of the test wrong-rate (advisories in one period are correlated)
    ups = np.unique(pk_te); gi = {u: np.where(pk_te == u)[0] for u in ups}; bs = []
    for _ in range(300):
        ix = np.concatenate([gi[u] for u in rng.choice(ups, len(ups))]); ii = iss[ix]
        if ii.sum(): bs.append((Y[te][ix][ii] == 0).mean())
    r["wrong_rate_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    r["holds"] = bool(r["wrong_rate_issued"] <= alpha)
    # same issue rate with simple rules
    q = 1 - r["issue_rate"]
    for nm, score in (("cloud_rule", X[te, 3]), ("front_strength_rule", X[te, 0]), ("random", rng.random(te.sum()))):
        r[nm] = evaluate(score >= np.quantile(score, q), Y[te])
    # by season, global threshold vs Mondrian (threshold per season, chosen on that season's calibration data)
    mte, mca = monsoon[te], monsoon[ca]
    r["season_global"] = {"monsoon": evaluate(iss[mte], Y[te][mte])["wrong_rate_issued"], "rest": evaluate(iss[~mte], Y[te][~mte])["wrong_rate_issued"]}
    mond = {}
    for nm, mc, mt in (("monsoon", mca, mte), ("rest", ~mca, ~mte)):
        tk = ltt(P[ca][mc], Y[ca][mc], alpha)
        if tk is None: mond[nm] = dict(tau=None); continue
        ii = P[te][mt] >= tk; mond[nm] = dict(tau=float(tk), **evaluate(ii, Y[te][mt]))
    r["season_mondrian"] = mond
    RES["ltt"][str(alpha)] = r
    log("alpha", alpha, {k: r[k] for k in ("tau", "issue_rate", "wrong_rate_issued", "wrong_removed", "right_kept", "holds")})
save()

# risk-coverage curve figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for nm, score, c in (("reliability model", P[te], "r"), ("cloud rule", X[te, 3], "b"), ("front strength", X[te, 0], "g")):
    qs = np.linspace(0, 0.95, 40); xs, ys = [], []
    for qq in qs:
        ii = score >= np.quantile(score, qq); xs.append(ii.mean()); ys.append((Y[te][ii] == 0).mean())
    ax[0].plot(xs, ys, c + "-", label=nm)
ax[0].set_xlabel("share of advisories issued"); ax[0].set_ylabel("wrong-advisory rate among issued"); ax[0].invert_xaxis(); ax[0].legend()
ax[0].set_title("Risk vs coverage, test 2018-2022")
al = [a for a in RES["ltt"] if RES["ltt"][a].get("tau") is not None]
ax[1].plot([float(a) for a in al], [RES["ltt"][a]["wrong_rate_issued"] for a in al], "ro-", label="achieved (test)")
ax[1].plot([0.2, 0.6], [0.2, 0.6], "k:", label="target alpha"); ax[1].set_xlabel("target alpha"); ax[1].set_ylabel("wrong rate"); ax[1].legend()
ax[1].set_title("Learn-then-Test guarantee")
plt.tight_layout(); plt.savefig(f"{W}/risk_coverage.png", dpi=110); plt.close()

# ---------------- 5. bulletin, SeaVoice codes, dashboard ----------------
# production alpha: the smallest certified alpha that still issues at least a quarter of candidates on CALIBRATION data
ALPHA_PROD = None
for a_ in al:
    if (P[ca] >= RES["ltt"][a_]["tau"]).mean() >= 0.25: ALPHA_PROD = a_; break
if ALPHA_PROD is None:
    ALPHA_PROD = al[-1] if al else "none"
TAU = RES["ltt"][ALPHA_PROD]["tau"] if ALPHA_PROD != "none" else 0.5
RES["production"] = dict(alpha=ALPHA_PROD, tau=TAU)
AP = float(ALPHA_PROD) if ALPHA_PROD != "none" else float("nan")
L = RES["ltt"].get(ALPHA_PROD) or evaluate(P[te] >= TAU, Y[te])
k_last = int(np.max(np.where(TE)[0]))
while not ADV[k_last].any(): k_last -= 1
sel = kk == k_last
issued_map = np.zeros((120, 220), bool); abst_map = np.zeros((120, 220), bool); pmap = np.full((120, 220), np.nan)
issued_map[yy[sel][P[sel] >= TAU], xx[sel][P[sel] >= TAU]] = True
abst_map[yy[sel][P[sel] < TAU], xx[sel][P[sel] < TAU]] = True
pmap[yy[sel], xx[sel]] = P[sel]
CENTRES = {"Chennai": (13.08, 80.29), "Nagapattinam": (10.77, 79.84), "Rameswaram": (9.29, 79.31), "Thoothukudi": (8.76, 78.13),
           "Kanyakumari": (8.08, 77.55), "Kochi": (9.97, 76.27), "Mangaluru": (12.87, 74.84), "Ratnagiri": (16.99, 73.30),
           "Mumbai": (18.94, 72.84), "Veraval": (20.90, 70.37), "Visakhapatnam": (17.69, 83.29), "Kakinada": (16.94, 82.25),
           "Paradip": (20.26, 86.67), "Digha": (21.63, 87.53), "Port Blair": (11.67, 92.74), "Colombo": (6.93, 79.84)}
DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def hav(a, b, c, d):
    a, b, c, d = map(np.deg2rad, (a, b, c, d))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))


def bearing(a, b, c, d):
    a, b, c, d = map(np.deg2rad, (a, b, c, d))
    br = np.degrees(np.arctan2(np.sin(d - b) * np.cos(c), np.cos(a) * np.sin(c) - np.sin(a) * np.cos(c) * np.cos(d - b))) % 360
    return DIRS[int((br + 22.5) // 45) % 8]


# SeaVoice codec (same layout as seavoice/phase1_signal/codec.py, version 1)
EPOCH = datetime(2020, 1, 1, tzinfo=timezone.utc)


def crc16(data):
    crc = 0xFFFF
    for bb in data:
        crc ^= bb << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1); crc &= 0xFFFF
    return crc


def pfz_code(issued, la0, lo0, la1, lo1, dist_km_, dirn, prob, mid, depth_m):
    mins = int((issued - EPOCH).total_seconds() // 60)
    body = struct.pack(">BBBIBhhhhBBBBBH", 1, 3, 0, mins, 72, round(la0 * 100), round(lo0 * 100), round(la1 * 100),
                       round(lo1 * 100), min(int(round(depth_m / 10)), 254), min(int(dist_km_), 254), 255, DIRS.index(dirn), int(prob), mid)
    b = body + struct.pack(">H", crc16(body)); return base64.b32encode(b).decode().rstrip("=")


lab, nlab = label(issued_map, structure=np.ones((3, 3)))
zones = []
issued_dt = datetime.fromisoformat(str(T[k_last])).replace(tzinfo=timezone.utc) + timedelta(days=4)
for z in range(1, nlab + 1):
    ys_, xs_ = np.where(lab == z)
    if len(ys_) < 2: continue
    cla, clo = float(LAT[ys_].mean()), float(LON[xs_].mean())
    name, (pla, plo) = min(CENTRES.items(), key=lambda kv: hav(kv[1][0], kv[1][1], cla, clo))
    d = float(hav(pla, plo, cla, clo)); dirn = bearing(pla, plo, cla, clo); pr = float(np.nanmean(pmap[ys_, xs_]))
    dep = float(np.nanmedian(DEPTH[ys_, xs_]))
    if d > 250: continue        # bulletin is for boats from these landing centres; the codec carries up to 254 km
    zones.append(dict(cells=int(len(ys_)), lat=round(cla, 2), lon=round(clo, 2), bbox=[float(LAT[ys_].min()), float(LON[xs_].min()),
                 float(LAT[ys_].max()), float(LON[xs_].max())], landing_centre=name, distance_km=round(d), direction_from_centre=dirn, depth_m=int(round(dep, -1)),
                 reliability=round(pr, 2)))
zones = sorted(zones, key=lambda z: -z["cells"])[:8]
for i, z in enumerate(zones):
    z["seavoice_code"] = pfz_code(issued_dt, *z["bbox"], z["distance_km"], z["direction_from_centre"], round(100 * z["reliability"]), i + 1, z["depth_m"])
RES["bulletin"] = dict(period_centre=str(T[k_last]), issued_utc=issued_dt.isoformat(), alpha=AP, tau=float(TAU),
                       candidates=int(sel.sum()), issued=int((P[sel] >= TAU).sum()), withheld=int((P[sel] < TAU).sum()), zones=zones)
save()

fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
ext = [LON[0] - 0.125, LON[-1] + 0.125, LAT[0] - 0.125, LAT[-1] + 0.125]
im = ax[0].imshow(SST8[k_last], origin="lower", extent=ext, cmap="RdYlBu_r"); plt.colorbar(im, ax=ax[0], label="SST (C)")
ax[0].set_title(f"SST, 8 days centred {T[k_last]}")
im = ax[1].imshow(LC[k_last], origin="lower", extent=ext, cmap="viridis"); plt.colorbar(im, ax=ax[1], label="log10 chl (mg/m3)")
ax[1].set_title("Chlorophyll (white = cloud, no data)")
ax[2].imshow(np.where(ocean, 0.0, np.nan), origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=3)
yy2, xx2 = np.where(abst_map); ax[2].scatter(LON[xx2], LAT[yy2], s=6, c="0.6", marker="x", label="withheld (not reliable enough)")
yy2, xx2 = np.where(issued_map); ax[2].scatter(LON[xx2], LAT[yy2], s=8, c="g", label="issued fishing zone")
for nm, (pla, plo) in CENTRES.items(): ax[2].plot(plo, pla, "k^", ms=4)
for z in zones: ax[2].annotate(f"{z['landing_centre']} {z['distance_km']} km {z['direction_from_centre']}", (z["lon"], z["lat"]), fontsize=7)
ax[2].set_title(f"Advisories: issued vs withheld (alpha={ALPHA_PROD})"); ax[2].legend(loc="lower left", fontsize=8)
for a in ax: a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3])
plt.tight_layout(); plt.savefig(f"{W}/bulletin_map.png", dpi=110); plt.close()

with open(f"{W}/bulletin.md", "w", encoding="utf-8") as fh:
    fh.write(f"# OceanWatch fishing-zone bulletin (research prototype, not an official advisory)\n\n")
    fh.write(f"Period: 8 days centred {T[k_last]} · issued {issued_dt:%Y-%m-%d %H:%M} UTC · valid 72 h\n\n")
    fh.write(f"Of {RES['bulletin']['candidates']} candidate cells, {RES['bulletin']['issued']} issued and {RES['bulletin']['withheld']} "
             f"withheld. Threshold certified on 2015-2017 data so that at most {AP:.0%} of issued advisories "
             f"are wrong (95% confidence).\n\n| # | Landing centre | Distance | Direction | Depth | Reliability | Cells | SeaVoice code |\n|---|---|---|---|---|---|---|---|\n")
    for i, z in enumerate(zones):
        fh.write(f"| {i+1} | {z['landing_centre']} | {z['distance_km']} km | {z['direction_from_centre']} | {z['depth_m']} m | {z['reliability']:.2f} | {z['cells']} | `{z['seavoice_code']}` |\n")


def b64(p): return base64.b64encode(open(p, "rb").read()).decode()


rows = "".join(f"<tr><td>{i+1}</td><td>{z['landing_centre']}</td><td>{z['distance_km']} km {z['direction_from_centre']}</td>"
               f"<td>{z['reliability']:.2f}</td><td><code>{z['seavoice_code']}</code></td></tr>" for i, z in enumerate(zones))
html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OceanWatch bulletin</title><style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:auto;padding:16px;background:#f7f9fb;color:#123}}
img{{max-width:100%}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccd;padding:4px 8px}}.k{{display:inline-block;margin:6px 14px 6px 0}}
.k b{{font-size:1.6em;display:block}}</style></head><body>
<h1>OceanWatch: fishing-zone bulletin</h1><p>Research prototype, not an official INCOIS advisory. Period centred {T[k_last]}.</p>
<div class="k"><b>{RES['bulletin']['issued']}</b>cells issued</div><div class="k"><b>{RES['bulletin']['withheld']}</b>withheld</div>
<div class="k"><b>{L['wrong_rate_issued']:.0%}</b>wrong among issued (test 2018-22, target {AP:.0%})</div>
<div class="k"><b>{L['wrong_removed']:.0%}</b>of wrong advisories removed</div><div class="k"><b>{RES['no_abstention_test']['wrong_rate']:.0%}</b>wrong without abstention</div>
<img src="data:image/png;base64,{b64(f'{W}/bulletin_map.png')}"><h2>Zones and SeaVoice codes</h2>
<table><tr><th>#</th><th>Nearest landing centre</th><th>Distance, direction</th><th>Reliability</th><th>SeaVoice code (40 chars)</th></tr>{rows}</table>
<h2>Does abstention work?</h2><img src="data:image/png;base64,{b64(f'{W}/risk_coverage.png')}"></body></html>"""
open(f"{W}/dashboard.html", "w", encoding="utf-8").write(html)
RES["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); save(); log("DONE")

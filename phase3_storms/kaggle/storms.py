"""OceanWatch Phase 3 (Storms): does ocean state help forecast rapid intensification (RI) in the North Indian Ocean?

Data   IBTrACS v04 North Indian basin best tracks (JTWC 1-min winds, USA_WIND), 6-hourly, 1982-2025.
       NOAA OISST v2.1 daily SST (0.5 deg, 5S-25N, 45-100E), Hobday climatology 1982-2011.
       NCEP/NCAR Reanalysis 1, 6-hourly u, v (850 and 200 hPa) and relative humidity (700 hPa).
Target RI = intensity rise >= 30 kt in the next 24 h, over water at t and t+24 h (SHIPS-RII convention).
Features (all known at forecast time; position at t+24 h is the best-track position, the usual
       "perfect track" assumption of SHIPS developmental data):
   base   intensity, 12 h change, lat, lon, motion, distance to land, month, basin, deep-layer shear, RH700
   +SST   SST ahead of the storm, empirical MPI, potential (MPI - V)
   +ocean + heat-content proxies: SST anomaly ahead, marine-heatwave flag, 30-day warm persistence,
          30-day mean anomaly, cold wake under the storm
H5     ocean state improves RI probability forecasts: Brier skill and AUROC, base vs +ocean, storm bootstrap.
Trust  24 h intensity-change intervals (split conformal, Mondrian by predicted RI risk, conformalized
       quantile regression), coverage reported ON RI cases, not only overall.
Cases  Ockhi 2017, Fani 2019, Amphan 2020, Tauktae 2021, Mocha 2023, Biparjoy 2023 (leave-one-season-out).
"""
import os, io, sys, json, time, urllib.request
import numpy as np, pandas as pd, xarray as xr
from concurrent.futures import ThreadPoolExecutor
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

QUICK = os.environ.get("OW_QUICK") == "1"                       # local smoke test on a few years
W = os.environ.get("OW_OUT", "/kaggle/working"); os.makedirs(W, exist_ok=True)
TMP = os.environ.get("OW_TMP", "/tmp"); os.makedirs(TMP, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
RES = {}
save = lambda: json.dump(RES, open(f"{W}/storms_results.json", "w"), indent=2, default=float)
Y0, Y1 = (2016, 2021) if QUICK else (1982, 2025)
rng = np.random.default_rng(0)

# ---- robust OISST v2.1 loader (same as Phase 1): ERDDAP per year, missing days from NOAA NCEI, never stale ----
OI_LAT = np.round(-4.875 + 0.5 * np.arange(61), 3); OI_LON = np.round(45.125 + 0.5 * np.arange(111), 3)
OI_HOSTS = ["https://coastwatch.pfeg.noaa.gov", "https://upwell.pfeg.noaa.gov"]
OI_ERD = ("/erddap/griddap/ncdcOisst21Agg_LonPM180.nc?sst%5B({a}):1:({b})%5D"
          "%5B(0.0):1:(0.0)%5D%5B(-5.0):2:(25.0)%5D%5B(45.0):2:(100.0)%5D")
OI_NCEI = ("https://www.ncei.noaa.gov/thredds/ncss/grid/OisstBase/NetCDF/V2.1/AVHRR/{ym}/"
           "oisst-avhrr-v02r01.{ymd}{pre}.nc?var=sst&north=25.2&south=-5&west=45&east=100.2&accept=netcdf")
OI_DIR = f"{TMP}/oisst"; os.makedirs(OI_DIR, exist_ok=True)


def _oi_grid(da):
    da = da.rename({k: v for k, v in (("latitude", "lat"), ("longitude", "lon")) if k in da.dims})
    if "zlev" in da.dims: da = da.isel(zlev=0)
    return da.sel(lat=OI_LAT, lon=OI_LON, method="nearest", tolerance=0.01)


OI_FULL = "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/{ym}/oisst-avhrr-v02r01.{ymd}{pre}.nc"


def _oi_day(d):
    s = str(d).replace("-", ""); f = f"{OI_DIR}/d{s}.npy"
    if os.path.exists(f): return np.load(f)
    err = None
    for k in range(8):
        for tmpl in (OI_NCEI, OI_FULL):                  # subset service first, whole daily file as fallback
            for pre in ("", "_preliminary"):
                try:
                    tf = f"{OI_DIR}/tmp_{s}.nc"
                    urllib.request.urlretrieve(tmpl.format(ym=s[:6], ymd=s, pre=pre), tf)
                    with xr.open_dataset(tf) as ds:          # NetCDF4 (HDF5) needs a real file, not BytesIO
                        v = _oi_grid(ds["sst"]).values[0].astype(np.float32)
                    os.remove(tf); np.save(f, v); return v
                except Exception as e:
                    err = e
        time.sleep(min(15 * (k + 1), 120))
    raise RuntimeError(f"NCEI day {d} failed: {err!r}")


def oisst_year(y, end=None):
    want = np.arange(np.datetime64(f"{y}-01-01"), np.datetime64(end or f"{y}-12-31") + 1)
    have = {}; f = f"{OI_DIR}/e{y}.nc"
    for k in range(4):
        try:
            if not os.path.exists(f):
                urllib.request.urlretrieve(OI_HOSTS[k % 2] + OI_ERD.format(a=f"{want[0]}T12:00:00Z",
                                                                            b=f"{want[-1]}T12:00:00Z"), f)
            da = _oi_grid(xr.open_dataset(f)["sst"]).load()
            for t, v in zip(da.time.values.astype("datetime64[D]"), da.values): have[t] = v.astype(np.float32)
            break
        except Exception as e:
            log("erddap retry", y, repr(e)[:100])
            if os.path.exists(f): os.remove(f)
            time.sleep(20 * (k + 1))
    miss = [d for d in want if d not in have]
    if miss:
        with ThreadPoolExecutor(4) as ex:
            for d, v in zip(miss, ex.map(_oi_day, miss)): have[d] = v
    out = np.stack([have[d] for d in want]); assert out.shape == (len(want), 61, 111), out.shape
    log(f"oisst {y}: {len(want)} days, {len(miss)} filled from NCEI")
    return out, want


# ---------------- 1. best tracks ----------------
IB = "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/{v}/access/csv/ibtracs.NI.list.{v}.csv"
f = f"{TMP}/ibtracs_ni.csv"
for v in ("v04r01", "v04r00"):
    try:
        if not os.path.exists(f): urllib.request.urlretrieve(IB.format(v=v), f)
        RES["ibtracs_version"] = v; break
    except Exception as e:
        log("ibtracs", v, repr(e)[:100])
cols = ["SID", "SEASON", "SUBBASIN", "NAME", "ISO_TIME", "NATURE", "LAT", "LON", "USA_WIND", "NEWDELHI_WIND",
        "DIST2LAND", "STORM_SPEED", "STORM_DIR"]
df = pd.read_csv(f, skiprows=[1], usecols=cols, low_memory=False, keep_default_na=False)
for c in ["SEASON", "LAT", "LON", "USA_WIND", "NEWDELHI_WIND", "DIST2LAND", "STORM_SPEED", "STORM_DIR"]:
    df[c] = pd.to_numeric(df[c].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
df["t"] = pd.to_datetime(df.ISO_TIME)
df = df[(df.t.dt.hour % 6 == 0) & (df.t.dt.minute == 0) & df.SEASON.between(Y0, Y1)].copy()
df = df.drop_duplicates(["SID", "t"]).sort_values(["SID", "t"]).reset_index(drop=True)
key = df.set_index(["SID", "t"])


def shifted(col, hours):
    idx = pd.MultiIndex.from_arrays([df.SID, df.t + pd.Timedelta(hours=hours)])
    return key[col].reindex(idx).values


df["V"] = df.USA_WIND
df["V24"] = shifted("USA_WIND", 24); df["Vm12"] = shifted("USA_WIND", -12)
df["LAT24"] = shifted("LAT", 24); df["LON24"] = shifted("LON", 24); df["D2L24"] = shifted("DIST2LAND", 24)
df["VI"] = df.NEWDELHI_WIND; df["VI24"] = shifted("NEWDELHI_WIND", 24)
df["dV24"] = df.V24 - df.V
ok = (df.V >= 25) & df.V24.notna() & (df.DIST2LAND > 0) & (df.D2L24 > 0) & df.LAT.between(-5, 30) & df.LON.between(40, 100)
S = df[ok].copy().reset_index(drop=True)
S["RI"] = (S.dV24 >= 30).astype(int)
S["dV12"] = S.V - S.Vm12
S["month_s"] = np.sin(2 * np.pi * S.t.dt.month / 12); S["month_c"] = np.cos(2 * np.pi * S.t.dt.month / 12)
S["AS"] = (S.SUBBASIN.str.strip() == "AS").astype(int)
RES["samples"] = dict(n=int(len(S)), storms=int(S.SID.nunique()), ri=int(S.RI.sum()), ri_rate=float(S.RI.mean()),
                      seasons=[int(S.SEASON.min()), int(S.SEASON.max())])
log("samples", RES["samples"]); save()

# ---------------- 2. ocean features (OISST) ----------------
arrs, days = [], []
for y in range(Y0, Y1 + 1):
    v, t = oisst_year(y); arrs.append(v); days.append(t)
SST = np.concatenate(arrs); DAYS = np.concatenate(days); del arrs
doy = np.minimum((DAYS - DAYS.astype("datetime64[Y]")).astype(int), 364)
base = DAYS <= np.datetime64("2011-12-31")
if QUICK: base = DAYS <= np.datetime64("2019-12-31")
CLIM = np.full((365, 61, 111), np.nan, np.float32); THR = CLIM.copy()
for d in range(365):
    win = np.isin(doy, [(d + k) % 365 for k in range(-5, 6)]) & base
    with np.errstate(all="ignore"):
        CLIM[d] = np.nanmean(SST[win], 0); THR[d] = np.nanpercentile(SST[win], 90, axis=0)
ANOM = SST - CLIM[doy]; HOT = (SST > THR[doy]).astype(np.float32); HOT[np.isnan(SST)] = np.nan
log("climatology done")
day0 = DAYS[0]


def box(arr, di, lat, lon, r=1):
    """nan-mean over a (2r+1)^2 box of 0.5 deg cells around (lat, lon) on day index di; nan outside grid."""
    out = np.full(len(di), np.nan, np.float32)
    iy = np.round((lat - OI_LAT[0]) / 0.5).astype(int); ix = np.round((lon - OI_LON[0]) / 0.5).astype(int)
    good = (di >= 0) & (di < len(arr)) & (iy >= 0) & (iy < 61) & (ix >= 0) & (ix < 111) & np.isfinite(lat) & np.isfinite(lon)
    for k in np.where(good)[0]:
        y0, y1 = max(iy[k] - r, 0), min(iy[k] + r + 1, 61); x0, x1 = max(ix[k] - r, 0), min(ix[k] + r + 1, 111)
        a = arr[di[k], y0:y1, x0:x1]
        if np.isfinite(a).any(): out[k] = np.nanmean(a)
    return out


def window_mean(arr, di, lat, lon, n):
    acc = np.zeros(len(di)); cnt = np.zeros(len(di))
    for k in range(1, n + 1):
        v = box(arr, di - k, lat, lon); m = np.isfinite(v); acc[m] += v[m]; cnt[m] += 1
    with np.errstate(all="ignore"):
        return np.where(cnt > 0, acc / cnt, np.nan)


di = ((S.t.values.astype("datetime64[D]") - day0).astype(int))
la, lo, la24, lo24 = S.LAT.values, S.LON.values, S.LAT24.values, S.LON24.values
S["sst_now"] = box(SST, di, la, lo)
S["sst_ahead"] = box(SST, di - 1, la24, lo24)               # day before, at the position 24 h ahead: pre-storm water
S["ssta_ahead"] = box(ANOM, di - 1, la24, lo24)
S["mhw_ahead"] = box(HOT, di - 1, la24, lo24)
S["warm30"] = window_mean(HOT, di, la24, lo24, 30)          # share of last 30 days above the heatwave threshold
S["ssta30"] = window_mean(ANOM, di, la24, lo24, 30)          # 30-day mean anomaly: slow heat build-up
S["wake"] = S.sst_now - box(SST, di - 3, la, lo)            # cooling under the storm (shallow warm layer)
S["mpi"] = 28.2 + 55.8 * np.exp(0.1813 * (S.sst_ahead - 30.0))   # DeMaria & Kaplan (1994) empirical MPI, kt
S["pot"] = S.mpi - S.V
log("ocean features done; coverage", float(S.sst_ahead.notna().mean()))

# ---------------- 3. atmosphere (NCEP/NCAR R1, 6-hourly) ----------------
NC = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis/pressure/{v}.{y}.nc"


try:                                   # pure-Python OPeNDAP client: Kaggle's netCDF-C build cannot open remote URLs
    import pydap  # noqa: F401
except ImportError:
    import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pydap"], check=False)


def ncep(v, y, lev):
    for k in range(6):
        for eng in ("pydap", "netcdf4"):
            try:
                url = NC.format(v=v, y=y)
                ds = xr.open_dataset(url, engine=eng)
                a = ds[v].sel(level=lev, lat=slice(40, -10), lon=slice(30, 110)).load()
                return a
            except Exception as e:
                log("ncep retry", eng, v, y, repr(e)[:120])
        time.sleep(20 * (k + 1))
    raise RuntimeError(f"ncep {v} {y}")


jobs = [(v, y, lev) for y in sorted(S.t.dt.year.unique()) for v, lev in (("uwnd", [850, 200]), ("vwnd", [850, 200]), ("rhum", 700))]
got = [ncep(*j) for j in jobs]                                  # sequential: netCDF/OPeNDAP is not thread-safe
A = {}
for (v, y, lev), a in zip(jobs, got): A[(v, y)] = a
log("ncep done", len(A))


def atm_feats(row_t, lat, lon):
    y = row_t.year; t = np.datetime64(row_t.to_datetime64())
    u = A[("uwnd", y)].sel(time=t, method="nearest"); v = A[("vwnd", y)].sel(time=t, method="nearest")
    rh = A[("rhum", y)].sel(time=t, method="nearest")
    sl = dict(lat=slice(lat + 5, lat - 5), lon=slice(lon - 5, lon + 5))
    uu, vv = u.sel(**sl), v.sel(**sl)
    du = float((uu.sel(level=200) - uu.sel(level=850)).mean()); dv = float((vv.sel(level=200) - vv.sel(level=850)).mean())
    return np.hypot(du, dv) * 1.944, float(rh.sel(**sl).mean()), float(uu.sel(level=200).mean()) * 1.944


F = np.array([atm_feats(t, a, b) for t, a, b in zip(S.t, S.LAT, S.LON)])
S["shear"], S["rh700"], S["u200"] = F[:, 0], F[:, 1], F[:, 2]
S.to_csv(f"{W}/ri_samples.csv", index=False)
log("atmosphere features done")

# ---------------- 4. RI probability models ----------------
FS = {
    "base": ["V", "dV12", "LAT", "LON", "STORM_SPEED", "DIST2LAND", "month_s", "month_c", "AS", "shear", "rh700", "u200"],
}
FS["base+SST"] = FS["base"] + ["sst_ahead", "mpi", "pot"]
FS["base+ocean"] = FS["base+SST"] + ["ssta_ahead", "mhw_ahead", "warm30", "ssta30", "wake"]
if QUICK:
    TR, CA, TE = S.SEASON <= 2018, S.SEASON == 2019, S.SEASON >= 2020
else:
    TR, CA, TE = S.SEASON <= 2012, S.SEASON.between(2013, 2017), S.SEASON >= 2018
RES["split"] = {k: dict(n=int(m.sum()), ri=int(S.RI[m].sum())) for k, m in (("train", TR), ("cal", CA), ("test", TE))}


def hgb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                          min_samples_leaf=20, random_state=0)


def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def fit_predict(cols, tr, ca, te, kind="hgb"):
    X = S[cols].values.astype(float); y = S.RI.values
    if kind == "hgb":
        m = hgb().fit(X[tr], y[tr]); raw = lambda m_: m.predict_proba(X[m_])[:, 1]
    else:
        mu = np.nanmean(X[tr], 0); sd = np.nanstd(X[tr], 0) + 1e-9
        Z = np.nan_to_num((X - mu) / sd); m = LogisticRegression(C=0.5, max_iter=2000).fit(Z[tr], y[tr])
        raw = lambda m_: m.predict_proba(Z[m_])[:, 1]
    pl = LogisticRegression(C=100).fit(logit(raw(ca))[:, None], y[ca])            # Platt on calibration years
    return pl.predict_proba(logit(raw(te))[:, None])[:, 1]


def bss(p, y, clim): return 1 - np.mean((p - y) ** 2) / np.mean((clim - y) ** 2)


def scores(p, y, clim):
    return dict(brier=float(np.mean((p - y) ** 2)), bss=float(bss(p, y, clim)), auroc=float(roc_auc_score(y, p)),
                auprc=float(average_precision_score(y, p)), base_rate=float(y.mean()))


yte = S.RI.values[TE]; clim = float(S.RI[TR].mean())
P = {}
RES["test"] = {}
for kind in ("logistic", "hgb"):
    for name, cols in FS.items():
        P[(kind, name)] = fit_predict(cols, TR.values, CA.values, TE.values, kind)
        RES["test"][f"{kind}/{name}"] = scores(P[(kind, name)], yte, clim)
        log("test", kind, name, RES["test"][f"{kind}/{name}"])
save()

# storm bootstrap of the H5 difference
sid = S.SID.values[TE]; us = np.unique(sid); groups = {s: np.where(sid == s)[0] for s in us}
RES["h5_bootstrap"] = {}
for kind in ("logistic", "hgb"):
    for name in ("base+SST", "base+ocean"):
        a, b = P[(kind, "base")], P[(kind, name)]; dB, dA = [], []
        for _ in range(1000):
            ix = np.concatenate([groups[s] for s in rng.choice(us, len(us))])
            if yte[ix].sum() == 0 or yte[ix].sum() == len(ix): continue
            dB.append(bss(b[ix], yte[ix], clim) - bss(a[ix], yte[ix], clim))
            dA.append(roc_auc_score(yte[ix], b[ix]) - roc_auc_score(yte[ix], a[ix]))
        RES["h5_bootstrap"][f"{kind}/{name}-base"] = dict(
            d_bss=float(np.mean(dB)), d_bss_ci=[float(np.percentile(dB, 2.5)), float(np.percentile(dB, 97.5))],
            d_auroc=float(np.mean(dA)), d_auroc_ci=[float(np.percentile(dA, 2.5)), float(np.percentile(dA, 97.5))],
            p_better_bss=float(np.mean(np.array(dB) > 0)))
        log("H5", kind, name, RES["h5_bootstrap"][f"{kind}/{name}-base"])
save()

# leave-one-season-out over every season (more RI cases, and case-study forecasts nobody trained on)
OOF = {n: np.full(len(S), np.nan) for n in FS}
seasons = sorted(S.SEASON.unique())
for s in seasons:
    te = (S.SEASON == s).values
    if te.sum() == 0: continue
    ca = S.SEASON.isin([s - 1, s + 1, s - 2, s + 2]).values & ~te
    tr = ~te & ~ca
    if S.RI[tr].sum() < 5 or S.RI[ca].sum() < 2: continue
    for n, cols in FS.items(): OOF[n][te] = fit_predict(cols, tr, ca, te, "hgb")
m = np.isfinite(OOF["base"]); y = S.RI.values
RES["loso"] = {n: scores(OOF[n][m], y[m], y[m].mean()) for n in FS}
sid_all = S.SID.values[m]; us2 = np.unique(sid_all); g2 = {s: np.where(sid_all == s)[0] for s in us2}
dB = []
for _ in range(1000):
    ix = np.concatenate([g2[s] for s in rng.choice(us2, len(us2))])
    dB.append(bss(OOF["base+ocean"][m][ix], y[m][ix], y[m].mean()) - bss(OOF["base"][m][ix], y[m][ix], y[m].mean()))
RES["loso"]["d_bss_ocean_minus_base"] = dict(mean=float(np.mean(dB)), ci=[float(np.percentile(dB, 2.5)), float(np.percentile(dB, 97.5))])
log("LOSO", RES["loso"]); save()

# permutation importance (test AUROC drop), +ocean HGB
X = S[FS["base+ocean"]].values.astype(float)
mdl = hgb().fit(X[TR.values], S.RI.values[TR.values]); base_auc = roc_auc_score(yte, mdl.predict_proba(X[TE.values])[:, 1])
imp = {}
for j, c in enumerate(FS["base+ocean"]):
    d = []
    for r in range(5):
        Xp = X[TE.values].copy(); Xp[:, j] = rng.permutation(Xp[:, j]); d.append(base_auc - roc_auc_score(yte, mdl.predict_proba(Xp)[:, 1]))
    imp[c] = float(np.mean(d))
RES["permutation_importance_auroc"] = dict(sorted(imp.items(), key=lambda kv: -kv[1])); save()

# ---------------- 5. trust: 24 h intensity-change intervals, coverage ON RI ----------------
cols = FS["base+ocean"]; X = S[cols].values.astype(float); yv = S.dV24.values.astype(float)
tr, ca, te = TR.values, CA.values, TE.values
reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0).fit(X[tr], yv[tr])
pc, pt = reg.predict(X[ca]), reg.predict(X[te])
alpha = 0.1
q = np.quantile(np.abs(yv[ca] - pc), np.ceil((ca.sum() + 1) * (1 - alpha)) / ca.sum())
ri_te = S.RI.values[te] == 1


def cov(lo, hi): inside = (yv[te] >= lo) & (yv[te] <= hi); return dict(all=float(inside.mean()), on_RI=float(inside[ri_te].mean()), off_RI=float(inside[~ri_te].mean()), mean_width_kt=float(np.mean(hi - lo)))


T = {"split": cov(pt - q, pt + q)}
# Mondrian by predicted RI risk (known at forecast time): low / mid / high tercile of calibrated RI probability
clf = hgb().fit(X[tr], S.RI.values[tr]); rc, rt = clf.predict_proba(X[ca])[:, 1], clf.predict_proba(X[te])[:, 1]
edges = np.quantile(rc, [1 / 3, 2 / 3]); bc, bt = np.digitize(rc, edges), np.digitize(rt, edges)
lo, hi = np.zeros(te.sum()), np.zeros(te.sum())
for b in range(3):
    r = np.abs(yv[ca][bc == b] - pc[bc == b]); n = len(r)
    qb = np.quantile(r, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)); lo[bt == b], hi[bt == b] = pt[bt == b] - qb, pt[bt == b] + qb
T["mondrian_by_risk"] = cov(lo, hi)
# conformalized quantile regression (Romano et al. 2019)
ql = HistGradientBoostingRegressor(loss="quantile", quantile=0.05, max_depth=3, max_iter=300, random_state=0).fit(X[tr], yv[tr])
qh = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_depth=3, max_iter=300, random_state=0).fit(X[tr], yv[tr])
s_ = np.maximum(ql.predict(X[ca]) - yv[ca], yv[ca] - qh.predict(X[ca]))
qq = np.quantile(s_, np.ceil((ca.sum() + 1) * (1 - alpha)) / ca.sum())
T["cqr"] = cov(ql.predict(X[te]) - qq, qh.predict(X[te]) + qq)
# CQR + Mondrian by risk
lo, hi = np.zeros(te.sum()), np.zeros(te.sum()); lt, ht = ql.predict(X[te]), qh.predict(X[te])
for b in range(3):
    r = s_[bc == b]; n = len(r); qb = np.quantile(r, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
    lo[bt == b], hi[bt == b] = lt[bt == b] - qb, ht[bt == b] + qb
T["cqr_mondrian_by_risk"] = cov(lo, hi)
T["rmse_dV24_kt"] = float(np.sqrt(np.mean((pt - yv[te]) ** 2)))
RES["intervals_test"] = T; log("intervals", T); save()

# ---------------- 6. case studies ----------------
CASES = [("OCKHI", 2017), ("FANI", 2019), ("AMPHAN", 2020), ("TAUKTAE", 2021), ("MOCHA", 2023), ("BIPARJOY", 2023)]
fig, axs = plt.subplots(2, 3, figsize=(16, 8)); RES["cases"] = {}
for ax, (nm, yr) in zip(axs.flat, CASES):
    m = (S.NAME.str.strip() == nm) & (S.SEASON == yr)
    if m.sum() == 0: ax.set_title(f"{nm} {yr}: not in sample"); continue
    d = S[m]; ax2 = ax.twinx()
    ax.plot(d.t, d.V, "k-", lw=2, label="intensity (kt)"); ax.set_ylabel("kt")
    ri_t = d.t[d.RI == 1]
    for t in ri_t: ax.axvspan(t, t + pd.Timedelta(hours=6), color="orange", alpha=0.3)
    ax2.plot(d.t, OOF["base"][m.values], "b--", label="P(RI) base"); ax2.plot(d.t, OOF["base+ocean"][m.values], "r-", label="P(RI) +ocean")
    ax2.set_ylim(0, 1); ax.set_title(f"{nm} {yr} (orange = RI began)"); ax.tick_params(axis="x", rotation=30)
    pb, po = OOF["base"][m.values], OOF["base+ocean"][m.values]; ri = d.RI.values == 1
    RES["cases"][f"{nm}_{yr}"] = dict(n=int(m.sum()), ri_points=int(ri.sum()), peak_kt=float(d.V.max()),
                                      mean_p_on_RI_base=float(np.nanmean(pb[ri])) if ri.any() else None,
                                      mean_p_on_RI_ocean=float(np.nanmean(po[ri])) if ri.any() else None,
                                      mean_p_off_RI_base=float(np.nanmean(pb[~ri])), mean_p_off_RI_ocean=float(np.nanmean(po[~ri])))
axs.flat[0].legend(loc="upper left", fontsize=8); axs.flat[0].figure.axes[-1].legend(loc="upper right", fontsize=8)
plt.tight_layout(); plt.savefig(f"{W}/case_studies.png", dpi=110); plt.close()

# reliability diagram (test, HGB)
plt.figure(figsize=(5, 5)); bins = np.linspace(0, 1, 11)
for name, c in (("base", "b"), ("base+ocean", "r")):
    p = P[("hgb", name)]; idx = np.digitize(p, bins) - 1; xs, ys = [], []
    for b in range(10):
        if (idx == b).sum() >= 10: xs.append(p[idx == b].mean()); ys.append(yte[idx == b].mean())
    plt.plot(xs, ys, c + "o-", label=name)
plt.plot([0, 1], [0, 1], "k:"); plt.xlabel("forecast P(RI)"); plt.ylabel("observed RI rate"); plt.legend(); plt.title("Reliability, test 2018-2025")
plt.savefig(f"{W}/reliability.png", dpi=110); plt.close()
RES["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); save(); log("DONE")

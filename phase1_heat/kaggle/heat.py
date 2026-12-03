"""OceanWatch Phase 1 (Heat): marine heatwaves in the North Indian Ocean, on real data.

Data   NOAA OISST v2.1 daily SST via NOAA PFEG ERDDAP, 1982-2025, 5S-25N, 45E-100E
       (Arabian Sea + Bay of Bengal), every 2nd grid point (0.5 degree).
MHW    Hobday et al. (2016): climatology and 90th-percentile threshold per pixel and day of
       year from 1982-2011 (11-day window, 31-day smoothing); events >= 5 days, gaps <= 2 days
       joined; category = intensity / (threshold - climatology).
Task   forecast WEEKLY SST anomaly and heatwave occurrence 1-4 weeks ahead from the last 8 weeks.
       Train 1982-2015 · validation/calibration 2016-2019 · test 2020-2025 (held out).
Models climatology · persistence · damped persistence (per pixel, per lead) · U-Net deep ensemble
       (5 members, Gaussian likelihood) - all on CPU.
Trust  probabilistic skill (CRPS, Brier skill, reliability) + split-conformal 90% intervals,
       coverage overall and ON HEATWAVE PIXELS, plus a regime-conditional (Mondrian) fix.
"""
import os, sys, io, json, time, urllib.request, traceback
import numpy as np
import xarray as xr
import torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

W = "/kaggle/working"; D = "/tmp/oisst"; os.makedirs(D, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
RES = {}
save = lambda: json.dump(RES, open(f"{W}/heat_results.json", "w"), indent=2)
Y0, Y1 = 1982, 2025

# ---- robust OISST v2.1 loader: ERDDAP per year, every missing day filled from NOAA NCEI, never stale ----
from concurrent.futures import ThreadPoolExecutor
OI_LAT = np.round(-4.875 + 0.5 * np.arange(61), 3); OI_LON = np.round(45.125 + 0.5 * np.arange(111), 3)
OI_HOSTS = ["https://coastwatch.pfeg.noaa.gov", "https://upwell.pfeg.noaa.gov"]
OI_ERD = ("/erddap/griddap/ncdcOisst21Agg_LonPM180.nc?sst%5B({a}):1:({b})%5D"
          "%5B(0.0):1:(0.0)%5D%5B(-5.0):2:(25.0)%5D%5B(45.0):2:(100.0)%5D")
OI_NCEI = ("https://www.ncei.noaa.gov/thredds/ncss/grid/OisstBase/NetCDF/V2.1/AVHRR/{ym}/"
           "oisst-avhrr-v02r01.{ymd}{pre}.nc?var=sst&north=25.2&south=-5&west=45&east=100.2&accept=netcdf")
OI_DIR = "/tmp/oisst"; os.makedirs(OI_DIR, exist_ok=True)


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
    """All days of year y (or up to `end`), on the 0.5 deg grid. Returns (values [t,61,111], dates)."""
    want = np.arange(np.datetime64(f"{y}-01-01"), np.datetime64(end or f"{y}-12-31") + 1)
    have = {}
    f = f"{OI_DIR}/e{y}.nc"
    for k in range(4):
        try:
            if not os.path.exists(f):
                urllib.request.urlretrieve(OI_HOSTS[k % 2] + OI_ERD.format(a=f"{want[0]}T12:00:00Z",
                                                                            b=f"{want[-1]}T12:00:00Z"), f)
            da = _oi_grid(xr.open_dataset(f)["sst"]).load()
            for t, v in zip(da.time.values.astype("datetime64[D]"), da.values): have[t] = v.astype(np.float32)
            break
        except Exception as e:
            print("erddap retry", y, repr(e)[:100], flush=True)
            if os.path.exists(f): os.remove(f)
            time.sleep(20 * (k + 1))
    miss = [d for d in want if d not in have]
    if miss:
        with ThreadPoolExecutor(4) as ex:
            for d, v in zip(miss, ex.map(_oi_day, miss)): have[d] = v
    out = np.stack([have[d] for d in want])
    assert out.shape == (len(want), 61, 111), out.shape
    print(f"oisst {y}: {len(want)} days, {len(miss)} filled from NCEI", flush=True)
    return out, want
# ---- end loader ----

# ---------------- 1. download ----------------
arrs, times = [], []
LAST = str(np.datetime64("today") - 21)                 # final year runs on into the current year
for y in range(Y0, Y1 + 1):
    v, t = oisst_year(y)
    if y == Y1:
        v2, t2 = oisst_year(Y1 + 1, LAST); v, t = np.concatenate([v, v2]), np.concatenate([t, t2])
    arrs.append(v); times.append(t)
    log(y, v.shape)
lat, lon = OI_LAT, OI_LON
SST = np.concatenate(arrs); TIME = np.concatenate(times).astype("datetime64[D]")
ocean = np.isfinite(SST).mean(0) > 0.95
RES["data"] = dict(days=int(len(TIME)), start=str(TIME[0]), end=str(TIME[-1]), grid=list(SST.shape[1:]),
                   ocean_pixels=int(ocean.sum()), resolution_deg=0.5)
save()

# ---------------- 2. Hobday climatology + threshold (1982-2011) ----------------
doy = np.array([(t - t.astype("datetime64[Y]")).astype(int) for t in TIME])
doy = np.minimum(doy, 364)                              # fold day 366 into 365
base = (TIME >= np.datetime64("1982-01-01")) & (TIME <= np.datetime64("2011-12-31"))
CLIM = np.full((365,) + SST.shape[1:], np.nan, np.float32); THR = CLIM.copy()
for d in range(365):
    win = np.isin(doy, [(d + k) % 365 for k in range(-5, 6)]) & base
    with np.errstate(all="ignore"):
        CLIM[d] = np.nanmean(SST[win], 0); THR[d] = np.nanpercentile(SST[win], 90, axis=0)
def smooth31(A):
    P = np.concatenate([A[-15:], A, A[:15]]); k = np.ones(31) / 31
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, P).astype(np.float32)
CLIM, THR = smooth31(CLIM), smooth31(THR)
ANOM = SST - CLIM[doy]; EXC = SST > THR[doy]
log("climatology done")

# ---------------- 3. MHW detection ----------------
MHW = np.zeros_like(EXC, dtype=bool)
ii, jj = np.nonzero(ocean)
for i, j in zip(ii, jj):
    e = EXC[:, i, j].astype(np.int8)
    # join gaps of <= 2 days between exceedances, then keep runs >= 5 days
    idx = np.flatnonzero(np.diff(np.r_[0, e, 0]))
    starts, ends = idx[::2], idx[1::2]
    runs = [(s, t) for s, t in zip(starts, ends) if t - s >= 5]
    merged = []
    for s, t in runs:
        if merged and s - merged[-1][1] <= 2: merged[-1] = (merged[-1][0], t)
        else: merged.append((s, t))
    for s, t in merged: MHW[s:t, i, j] = True
CAT = np.where(MHW, np.floor(ANOM / np.maximum(THR[doy] - CLIM[doy], 1e-3)), 0).clip(0, 4)
years = TIME.astype("datetime64[Y]").astype(int) + 1970
yr = np.arange(Y0, Y1 + 1)
MHWY = np.stack([MHW[years == y].sum(0) for y in yr]).astype(np.float32)        # heatwave days per year per pixel
mhw_days = MHWY[:, ocean].mean(1)
slope = np.polyfit(yr[:-1], mhw_days[:-1], 1)[0]                                # last year is partial: excluded
RES["mhw"] = dict(partial_last_year=True, mean_mhw_days_per_year={int(y): float(v) for y, v in zip(yr, mhw_days)},
                  trend_days_per_decade=float(slope * 10),
                  mean_days_1982_1991=float(mhw_days[:10].mean()), mean_days_2015_2024=float(mhw_days[33:43].mean()),
                  top_years=[int(y) for y in yr[np.argsort(-mhw_days)[:5]]])
save(); log("MHW", RES["mhw"]["trend_days_per_decade"], RES["mhw"]["top_years"])
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(yr, mhw_days, color="#c0392b"); ax[0].set_title("North Indian Ocean: mean marine-heatwave days per pixel per year")
tr = np.full(ocean.shape, np.nan)
tr[ocean] = np.polyfit(yr[:-1], MHWY[:-1][:, ocean], 1)[0] * 10
im = ax[1].pcolormesh(lon, lat, tr, cmap="Reds", shading="auto"); fig.colorbar(im, ax=ax[1], label="MHW days per decade")
ax[1].set_title("Trend in heatwave days (1982-2024)"); fig.tight_layout(); fig.savefig(f"{W}/mhw_climatology.png", dpi=120)

# ---------------- 4. weekly fields ----------------
nw = len(TIME) // 7
WA = np.nanmean(ANOM[:nw * 7].reshape(nw, 7, *ANOM.shape[1:]), 1)              # weekly anomaly
WM = MHW[:nw * 7].reshape(nw, 7, *MHW.shape[1:]).mean(1) >= 4 / 7               # in a heatwave most of the week
WT = (THR[doy] - CLIM[doy])[:nw * 7].reshape(nw, 7, *ANOM.shape[1:]).mean(1)    # threshold expressed as anomaly
WY = years[:nw * 7:7]; WDOY = doy[:nw * 7:7]
WA = np.where(ocean, np.nan_to_num(WA), 0).astype(np.float32)
HIST, LEADS = 8, 4
idx = np.arange(HIST, nw - LEADS)
split = {"train": idx[WY[idx] <= 2015], "cal": idx[(WY[idx] >= 2016) & (WY[idx] <= 2019)], "test": idx[WY[idx] >= 2020]}
RES["weekly"] = {k: int(len(v)) for k, v in split.items()}; save()
H, Wd = WA.shape[1:]; PH, PW = (-H) % 8, (-Wd) % 8

def X_of(ids):
    x = np.stack([WA[ids - k] for k in range(HIST)], 1)                         # (n, HIST, H, W)
    ang = 2 * np.pi * WDOY[ids] / 365
    s = np.broadcast_to(np.sin(ang)[:, None, None, None], (len(ids), 1, H, Wd))
    c = np.broadcast_to(np.cos(ang)[:, None, None, None], (len(ids), 1, H, Wd))
    x = np.concatenate([x, s, c, np.broadcast_to(ocean, (len(ids), 1, H, Wd))], 1)
    return np.pad(x, ((0, 0), (0, 0), (0, PH), (0, PW))).astype(np.float32)
def Y_of(ids):
    return np.stack([WA[ids + L] for L in range(1, LEADS + 1)], 1)

# ---------------- 5. baselines ----------------
Ytr, Ycal, Yte = Y_of(split["train"]), Y_of(split["cal"]), Y_of(split["test"])
last = lambda ids: WA[ids]
phi = np.zeros((LEADS, H, Wd), np.float32); sig_dp = np.zeros_like(phi)
for L in range(LEADS):
    x0, y0 = last(split["train"]), Ytr[:, L]
    phi[L] = (x0 * y0).sum(0) / np.maximum((x0 * x0).sum(0), 1e-6)
    sig_dp[L] = np.sqrt(((y0 - phi[L] * x0) ** 2).mean(0)) + 1e-3
clim_sd = np.sqrt((Ytr ** 2).mean(0)) + 1e-3                                    # per lead/pixel spread

# ---------------- 6. U-Net deep ensemble ----------------
class UNet(nn.Module):
    def __init__(s, cin, cout, w=32):
        super().__init__()
        blk = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GELU(), nn.Conv2d(b, b, 3, padding=1), nn.GELU())
        s.e1, s.e2, s.e3 = blk(cin, w), blk(w, 2 * w), blk(2 * w, 4 * w)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), blk(4 * w, 2 * w)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), blk(2 * w, w)
        s.out = nn.Conv2d(w, 2 * cout, 1); s.cout = cout
    def forward(s, x):
        a = s.e1(x); b = s.e2(nn.functional.max_pool2d(a, 2)); c = s.e3(nn.functional.max_pool2d(b, 2))
        b = s.d2(torch.cat([s.u2(c), b], 1)); a = s.d1(torch.cat([s.u1(b), a], 1))
        o = s.out(a); return o[:, :s.cout], o[:, s.cout:].clamp(-6, 3)

Xtr, Xcal, Xte = X_of(split["train"]), X_of(split["cal"]), X_of(split["test"])
pad = lambda y: np.pad(y, ((0, 0), (0, 0), (0, PH), (0, PW))).astype(np.float32)
mask = torch.tensor(np.pad(ocean, ((0, PH), (0, PW)))).float()
def train_member(seed, epochs=25, bs=32):
    torch.manual_seed(seed); g = np.random.default_rng(seed)
    net = UNet(Xtr.shape[1], LEADS); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt = torch.tensor(Xtr), torch.tensor(pad(Ytr))
    for ep in range(epochs):
        perm = g.permutation(len(Xt))
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]; mu, lv = net(Xt[b])
            nll = 0.5 * (lv + (Yt[b] - mu) ** 2 / lv.exp())
            loss = (nll * mask).sum() / (mask.sum() * len(b) * LEADS)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net.eval()
@torch.no_grad()
def ens_predict(nets, X):
    mus, vs = [], []
    for n in nets:
        out = [n(torch.tensor(X[k:k + 64])) for k in range(0, len(X), 64)]
        mus.append(torch.cat([o[0] for o in out]).numpy()); vs.append(torch.cat([o[1] for o in out]).exp().numpy())
    mus, vs = np.stack(mus), np.stack(vs)
    m = mus.mean(0); v = vs.mean(0) + mus.var(0)                     # mixture mean / variance
    return m[..., :H, :Wd], np.sqrt(v[..., :H, :Wd])
t0 = time.time(); nets = [train_member(s) for s in range(5)]
RES["unet_train_minutes"] = (time.time() - t0) / 60; save(); log("unet trained", RES["unet_train_minutes"])
m_cal, s_cal = ens_predict(nets, Xcal); m_te, s_te = ens_predict(nets, Xte)

# ---------------- 7. evaluation on 2020-2025 ----------------
from scipy.stats import norm
def crps_gauss(mu, sd, y):
    z = (y - mu) / sd; return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
te = split["test"]; ocean_b = np.broadcast_to(ocean, Yte[:, 0].shape)
Mte = np.stack([WM[te + L] for L in range(1, LEADS + 1)], 1); Tte = np.stack([WT[te + L] for L in range(1, LEADS + 1)], 1)
Mtr_rate = np.stack([WM[split["train"] + L] for L in range(1, LEADS + 1)], 1).mean(0)
models = {}
x_last = last(te)
for L in range(LEADS):
    y, msk, mh = Yte[:, L], ocean_b, Mte[:, L]
    preds = {"climatology": (np.zeros_like(y), np.broadcast_to(clim_sd[L], y.shape)),
             "persistence": (x_last, np.broadcast_to(clim_sd[L], y.shape)),
             "damped_persistence": (phi[L] * x_last, np.broadcast_to(sig_dp[L], y.shape)),
             "unet_ensemble": (m_te[:, L], s_te[:, L])}
    for name, (mu, sd) in preds.items():
        e = (mu - y)[msk]
        acc = np.corrcoef(mu[msk], y[msk])[0, 1] if name != "climatology" else 0.0
        p = 1 - norm.cdf(Tte[:, L], mu, sd)                                  # P(weekly anomaly above heatwave threshold)
        if name == "climatology": p = np.broadcast_to(Mtr_rate[L], y.shape)
        if name == "persistence": p = Mte[:, L] * 0 + WM[te][..., :, :]      # last week in heatwave -> 1
        pb, ob = p[msk].astype(float), mh[msk].astype(float)
        bs = np.mean((pb - ob) ** 2); bs_clim = np.mean((Mtr_rate[L][None].repeat(len(y), 0)[msk] - ob) ** 2)
        from sklearn.metrics import roc_auc_score
        models.setdefault(name, {})[f"lead{L+1}"] = dict(
            rmse=float(np.sqrt(np.mean(e ** 2))), acc=float(acc),
            crps=float(np.mean(crps_gauss(mu, sd, y)[msk])),
            brier=float(bs), brier_skill_vs_clim=float(1 - bs / bs_clim),
            mhw_auroc=float(roc_auc_score(ob, pb)) if 0 < ob.mean() < 1 and name != "climatology" else None,
            mhw_rate=float(ob.mean()))
RES["skill_test_2020_2025"] = models; save()
for L in range(LEADS):
    log(f"lead {L+1}: " + " | ".join(f"{n} rmse {models[n][f'lead{L+1}']['rmse']:.3f} acc {models[n][f'lead{L+1}']['acc']:.2f} "
                                     f"bss {models[n][f'lead{L+1}']['brier_skill_vs_clim']:.2f}" for n in models))

# ---------------- 8. conformal intervals: overall vs ON heatwaves ----------------
ALPHA = 0.10
def cq(s, a=ALPHA):
    s = np.sort(s[np.isfinite(s)])
    if len(s) == 0: return np.inf
    k = int(np.ceil((len(s) + 1) * (1 - a))) - 1
    return s[min(k, len(s) - 1)]
Mcal = np.stack([WM[split["cal"] + L] for L in range(1, LEADS + 1)], 1)
conf = {}
ocean_c = np.broadcast_to(ocean, Ycal[:, 0].shape)
for L in range(LEADS):
    sc = (np.abs(Ycal[:, L] - m_cal[:, L]) / s_cal[:, L])[ocean_c]
    q = cq(sc)
    st = np.abs(Yte[:, L] - m_te[:, L]) / s_te[:, L]
    cov = st <= q; mh = Mte[:, L]
    # regime-conditional (Mondrian): separate quantile for pixels whose LAST observed week was in a heatwave
    reg_c = np.broadcast_to(WM[split["cal"]], Ycal[:, 0].shape)[ocean_c]
    q_hot, q_cold = cq(sc[reg_c]), cq(sc[~reg_c])
    reg_t = WM[te]
    cov_m = np.where(reg_t, st <= q_hot, st <= q_cold)
    conf[f"lead{L+1}"] = dict(
        q=float(q), coverage=float(cov[ocean_b].mean()), coverage_on_mhw=float(cov[ocean_b & mh].mean()),
        coverage_off_mhw=float(cov[ocean_b & ~mh].mean()), mean_width_C=float((2 * q * s_te[:, L])[ocean_b].mean()),
        mondrian_coverage=float(cov_m[ocean_b].mean()), mondrian_coverage_on_mhw=float(cov_m[ocean_b & mh].mean()),
        mondrian_width_C=float((2 * np.where(reg_t, q_hot, q_cold) * s_te[:, L])[ocean_b].mean()))
RES["conformal_test"] = conf; save()
for L in range(LEADS):
    c = conf[f"lead{L+1}"]
    log(f"conformal lead {L+1}: cov {c['coverage']:.3f} on-MHW {c['coverage_on_mhw']:.3f} width {c['mean_width_C']:.2f}C"
        f" | mondrian on-MHW {c['mondrian_coverage_on_mhw']:.3f} width {c['mondrian_width_C']:.2f}C")

# ---------------- 9. figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for n in models:
    ax[0].plot(range(1, 5), [models[n][f"lead{L}"]["rmse"] for L in range(1, 5)], "o-", label=n)
    ax[1].plot(range(1, 5), [models[n][f"lead{L}"]["brier_skill_vs_clim"] for L in range(1, 5)], "o-", label=n)
ax[0].set(title="Weekly SST anomaly RMSE (test 2020-2025)", xlabel="lead (weeks)", ylabel="degC")
ax[1].set(title="Heatwave Brier skill vs climatology", xlabel="lead (weeks)"); ax[1].axhline(0, c="k", lw=0.5)
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{W}/skill.png", dpi=120)
k = int(np.argmax([(Mte[t, 1] & ocean).sum() for t in range(len(te))]))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
for a, (img, title, cm, lim) in zip(ax, [
        (np.where(ocean, Yte[k, 1], np.nan), "Observed weekly SST anomaly (2 weeks ahead)", "RdBu_r", (-2, 2)),
        (np.where(ocean, m_te[k, 1], np.nan), "U-Net ensemble forecast (lead 2 weeks)", "RdBu_r", (-2, 2)),
        (np.where(ocean, 1 - norm.cdf(Tte[k, 1], m_te[k, 1], s_te[k, 1]), np.nan), "Forecast heatwave probability", "magma", (0, 1))]):
    im = a.pcolormesh(lon, lat, img, cmap=cm, vmin=lim[0], vmax=lim[1], shading="auto"); a.set_title(title, fontsize=9)
    fig.colorbar(im, ax=a)
    if title.startswith("Forecast heatwave"): a.contour(lon, lat, np.where(ocean, Mte[k, 1], 0), levels=[0.5], colors="cyan", linewidths=0.8)
wk = TIME[(te[k] + 2) * 7]
fig.suptitle(f"OceanWatch Phase 1: week of {wk} (cyan = observed heatwave)"); fig.tight_layout(); fig.savefig(f"{W}/case_map.png", dpi=120)
RES["case_week"] = str(wk); RES["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); save(); log("DONE")

"""OceanWatch Phase 2 (Colour): clouds as masks (H2) and one shared ocean state (H1).

Data   MODIS-Aqua L3 daily chlorophyll-a (NASA, via NOAA PFEG ERDDAP erdMH1chla1day), 2003-01 to 2022-07,
       sampled every 12th 4-km pixel (0.5 deg) over 5S-25N, 45E-100E, keeping the REAL cloud gaps;
       NOAA OISST v2.1 daily SST on the same area. Weekly composites; anomalies vs 2003-2016 weekly climatology.
       Train 2003-2016 · calibration 2017-2018 · test 2019-2022 (held out).

R  Reconstruction under real clouds (H2). Hide observed pixels using the cloud mask of ANOTHER real week,
   predict them (mean + uncertainty). Same U-Net, four variants, 3 seeds each:
     A  real-cloud masks + mask channel + SST            ("clouds as masks", multimodal)
     B  random blob masks in training (tested on real clouds) + mask channel + SST
     C  interpolate-first: gaps pre-filled, no mask channel, + SST
     D  as A but without SST                              (does the second modality help?)
   Baselines: climatology, last week's value, Gaussian interpolation.
   Metrics on hidden pixels: RMSE, skill, CRPS, error by distance to nearest visible pixel,
   conformal 90% coverage overall and ON BLOOM pixels (top 10% anomalies).
F  One-week forecast (H1): separate SST model, separate chlorophyll model, one shared model; RMSE per target.
"""
import os, io, json, time, urllib.request, traceback
import numpy as np, xarray as xr, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, distance_transform_edt, binary_dilation

W, Dd = "/kaggle/working", "/tmp/oc"; os.makedirs(Dd, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
torch.set_num_threads(4); RES = {}
save = lambda: json.dump(RES, open(f"{W}/colour_results.json", "w"), indent=2)
Y0, Y1 = 2003, 2022
CHL = ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chla1day.nc?chlorophyll%5B({a}):1:({b})%5D"
       "%5B(25.0):12:(-5.0)%5D%5B(45.0):12:(100.0)%5D")
HOSTS = ["https://coastwatch.pfeg.noaa.gov", "https://upwell.pfeg.noaa.gov"]   # PFEG ERDDAP + its mirror


def fetch(url, f):
    for k in range(10):
        u = url.replace(HOSTS[0], HOSTS[k % 2])
        try:
            if not os.path.exists(f): urllib.request.urlretrieve(u, f)
            return xr.open_dataset(f)
        except Exception as e:
            log("retry", os.path.basename(f), u.split("/erddap")[0], repr(e)[:100])
            if os.path.exists(f): os.remove(f)
            time.sleep(min(30 * (k + 1), 180))
    raise RuntimeError("download failed " + f)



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

# ---------------- 1. data ----------------
C, S, T = [], [], []
for y in range(Y0, Y1 + 1):
    a, b = f"{y}-01-01T12:00:00Z", (f"{y}-12-31T12:00:00Z" if y < Y1 else "2022-07-24T12:00:00Z")
    sv, st = oisst_year(y, None if y < Y1 else "2022-07-24")
    s = xr.DataArray(sv, coords=dict(time=st.astype("datetime64[ns]") + np.timedelta64(12, "h"),
                                     latitude=OI_LAT, longitude=OI_LON), dims=("time", "latitude", "longitude"))
    c = fetch(CHL.format(a=a, b=b), f"{Dd}/chl{y}.nc")["chlorophyll"]
    c = c.sortby("latitude").interp(latitude=s.latitude, longitude=s.longitude, method="nearest",
                                     kwargs={"fill_value": None})
    c = c.reindex(time=s.time, method="nearest", tolerance=np.timedelta64(12, "h"))
    C.append(c.values.astype(np.float32)); S.append(s.values.astype(np.float32)); T.append(s.time.values)
    log(y, C[-1].shape, "obs frac", float(np.isfinite(C[-1]).mean()))
CH = np.concatenate(C); SS = np.concatenate(S); TIME = np.concatenate(T).astype("datetime64[D]")
lat, lon = s.latitude.values, s.longitude.values
ocean = np.isfinite(SS).mean(0) > 0.95
LCH = np.where((CH > 0) & ocean, np.log10(np.clip(CH, 1e-3, 100)), np.nan)

nw = len(TIME) // 7
with np.errstate(all="ignore"):
    WC = np.nanmean(LCH[:nw * 7].reshape(nw, 7, *LCH.shape[1:]), 1)
    WS = np.nanmean(SS[:nw * 7].reshape(nw, 7, *SS.shape[1:]), 1)
WY = TIME[:nw * 7:7].astype("datetime64[Y]").astype(int) + 1970
WOY = np.minimum(((TIME[:nw * 7:7] - TIME[:nw * 7:7].astype("datetime64[Y]")).astype(int)) // 7, 51)
OBS = np.isfinite(WC) & ocean
tr_w = WY <= 2016
clim_c = np.stack([np.nanmean(np.where(OBS[tr_w & (WOY == k)], WC[tr_w & (WOY == k)], np.nan), 0) for k in range(52)])
clim_s = np.stack([np.nanmean(WS[tr_w & (WOY == k)], 0) for k in range(52)])
AC = np.where(OBS & np.isfinite(clim_c[WOY]), WC - clim_c[WOY], np.nan).astype(np.float32)
OBS = np.isfinite(AC)
AS = np.where(ocean, np.nan_to_num(WS - clim_s[WOY]), 0).astype(np.float32)
mon = np.array([(np.datetime64(f"{y}-01-01") + 7 * k).astype("datetime64[M]").astype(int) % 12 + 1 for y, k in zip(WY, WOY)])
RES["data"] = dict(weeks=int(nw), start=str(TIME[0]), end=str(TIME[-1]), ocean_pixels=int(ocean.sum()),
                   daily_chl_observed_fraction=float(np.isfinite(LCH[:, ocean]).mean()),
                   weekly_chl_observed_fraction=float(OBS[:, ocean].mean()),
                   weekly_observed_by_month={int(m): float(OBS[mon == m][:, ocean].mean()) for m in range(1, 13)})
save(); log("data", RES["data"])

H, Wd = ocean.shape; PH, PW = (-H) % 8, (-Wd) % 8
P = lambda a: np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, PH), (0, PW)])
split = {"train": np.where(WY <= 2016)[0][1:], "cal": np.where((WY >= 2017) & (WY <= 2018))[0],
         "test": np.where(WY >= 2019)[0]}
anom_p90 = float(np.nanpercentile(AC[split["train"]][OBS[split["train"]]], 90))


def gauss_fill(x, m, s=2.0):
    """normalised convolution: fill unobserved pixels from nearby observed ones."""
    num = gaussian_filter(np.where(m, x, 0.0), s); den = gaussian_filter(m.astype(float), s)
    return np.where(m, x, np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0))


def random_blob_mask(frac, g):
    """random smooth blobs covering ~frac of the ocean (same amount of cloud, wrong shape)."""
    z = gaussian_filter(g.normal(size=(H, Wd)), 3)
    thr = np.quantile(z[ocean], 1 - frac) if 0 < frac < 1 else (np.inf if frac <= 0 else -np.inf)
    return ~(z >= thr)                                    # True = clear


def make_example(t, donor_clear, variant, g):
    vis = OBS[t] & donor_clear; hid = OBS[t] & ~donor_clear
    x_c = np.where(vis, AC[t], 0.0); prev = np.where(OBS[t - 1], AC[t - 1], 0.0)
    ang = 2 * np.pi * WOY[t] / 52
    sst = [AS[t], AS[t - 1]] if variant != "D" else []
    if variant == "C":
        x_c = gauss_fill(np.nan_to_num(AC[t]), vis); prev = gauss_fill(np.nan_to_num(AC[t - 1]), OBS[t - 1])
        ch = [x_c, prev] + sst
    else:
        ch = [x_c, vis.astype(np.float32), prev, OBS[t - 1].astype(np.float32)] + sst
    ch += [np.full((H, Wd), np.sin(ang)), np.full((H, Wd), np.cos(ang)), ocean.astype(np.float32)]
    return np.stack(ch).astype(np.float32), np.nan_to_num(AC[t]).astype(np.float32), hid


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
        o = s.out(a); return o[:, :s.cout], o[:, s.cout:].clamp(-7, 3)


# ---------------- R. reconstruction under real clouds ----------------
def donor_for(t, pool, g, variant):
    if variant == "B":   # same cloud AMOUNT as a real week, but random blob SHAPES
        return random_blob_mask(float(np.clip(1 - OBS[pool[g.integers(len(pool))]][ocean].mean(), 0.1, 0.8)), g) | ~ocean
    return OBS[pool[g.integers(len(pool))]] | ~ocean


def train_R(variant, seed, epochs=18, bs=16):
    g = np.random.default_rng(seed); torch.manual_seed(seed)
    tr = split["train"]; x0, _, _ = make_example(tr[0], OBS[tr[1]], variant, g)
    net = UNet(x0.shape[0], 1); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = g.permutation(tr)
        for k in range(0, len(perm), bs):
            xs, ys, ms = [], [], []
            for t in perm[k:k + bs]:
                x, y, hid = make_example(t, donor_for(t, tr, g, variant), variant, g)
                xs.append(x); ys.append(y); ms.append(hid)
            X, Y, M = (torch.tensor(P(np.stack(a))).float() for a in (xs, ys, ms))
            mu, lv = net(X); nll = 0.5 * (lv[:, 0] + (Y - mu[:, 0]) ** 2 / lv[:, 0].exp())
            loss = (nll * M).sum() / M.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return net.eval()


def eval_set(weeks, seed):
    """fixed real-cloud donors for evaluation (same for every method)."""
    g = np.random.default_rng(1000 + seed); return [(t, OBS[weeks[g.integers(len(weeks))]] | ~ocean) for t in weeks]


@torch.no_grad()
def predict_R(net, pairs, variant):
    mus, sds, ys, hs, xs = [], [], [], [], []
    for t, dc in pairs:
        x, y, hid = make_example(t, dc, variant, None)
        xs.append(x); ys.append(y); hs.append(hid)
    out_mu, out_sd = [], []
    for k in range(0, len(xs), 32):
        mu, lv = net(torch.tensor(P(np.stack(xs[k:k + 32]))).float())
        out_mu.append(mu[:, 0, :H, :Wd].numpy()); out_sd.append((0.5 * lv[:, 0, :H, :Wd]).exp().numpy())
    return np.concatenate(out_mu), np.concatenate(out_sd), np.stack(ys), np.stack(hs)


def baselines(pairs):
    out = {"climatology": [], "last_week": [], "gauss_interp": []}
    for t, dc in pairs:
        vis = OBS[t] & dc
        out["climatology"].append(np.zeros((H, Wd)))
        out["last_week"].append(np.where(OBS[t - 1], np.nan_to_num(AC[t - 1]), 0.0))
        out["gauss_interp"].append(gauss_fill(np.nan_to_num(AC[t]), vis))
    return {k: np.stack(v) for k, v in out.items()}


from scipy.stats import norm
def crps(mu, sd, y):
    z = (y - mu) / sd; return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))

test_pairs = eval_set(split["test"], 0); cal_pairs = eval_set(split["cal"], 1)
Yt = np.stack([np.nan_to_num(AC[t]) for t, _ in test_pairs]); Ht = np.stack([OBS[t] & ~dc for t, dc in test_pairs])
dist = np.stack([distance_transform_edt(~(OBS[t] & dc)) for t, dc in test_pairs])     # cells to nearest visible pixel
bloom = Ht & (Yt > anom_p90)
bins = [(1, 1.5), (1.5, 3.5), (3.5, 7.5), (7.5, 999)]
def rmse_report(pred):
    e = (pred - Yt)[Ht]; r = dict(rmse=float(np.sqrt(np.mean(e ** 2))))
    r["rmse_by_gap_distance"] = {f"{a}-{b}": float(np.sqrt(np.mean(((pred - Yt)[Ht & (dist >= a) & (dist < b)]) ** 2)))
                                 for a, b in bins if (Ht & (dist >= a) & (dist < b)).any()}
    r["rmse_on_blooms"] = float(np.sqrt(np.mean(((pred - Yt)[bloom]) ** 2)))
    return r
R = {"n_test_weeks": len(test_pairs), "hidden_pixels": int(Ht.sum()), "bloom_threshold_log10": anom_p90}
for k, v in baselines(test_pairs).items(): R[k] = rmse_report(v)
base_rmse = R["climatology"]["rmse"]
for variant in ["A", "B", "C", "D"]:
    runs = []
    for seed in range(3):
        t0 = time.time(); net = train_R(variant, seed)
        mu, sd, _, _ = predict_R(net, test_pairs, variant); mc, sc, yc, hc = predict_R(net, cal_pairs, variant)
        rep = rmse_report(mu); rep["skill_vs_clim"] = 1 - rep["rmse"] / base_rmse
        rep["crps"] = float(np.mean(crps(mu, sd, Yt)[Ht]))
        s_cal = (np.abs(yc - mc) / sc)[hc]; q = np.sort(s_cal)[int(np.ceil((len(s_cal) + 1) * 0.9)) - 1]
        cov = (np.abs(Yt - mu) / sd) <= q
        rep["conformal90"] = dict(coverage=float(cov[Ht].mean()), coverage_on_blooms=float(cov[bloom].mean()),
                                  mean_width_log10=float((2 * q * sd)[Ht].mean()))
        rep["minutes"] = (time.time() - t0) / 60; runs.append(rep)
        log(variant, seed, round(rep["rmse"], 4), rep["conformal90"])
    keys = ["rmse", "skill_vs_clim", "crps", "rmse_on_blooms"]
    R[f"unet_{variant}"] = {k: dict(mean=float(np.mean([r[k] for r in runs])), sd=float(np.std([r[k] for r in runs]))) for k in keys}
    R[f"unet_{variant}"]["rmse_by_gap_distance"] = {b: float(np.mean([r["rmse_by_gap_distance"][b] for r in runs]))
                                                    for b in runs[0]["rmse_by_gap_distance"]}
    R[f"unet_{variant}"]["conformal90"] = {k: float(np.mean([r["conformal90"][k] for r in runs])) for k in runs[0]["conformal90"]}
    RES["R_reconstruction"] = R; save()
    if variant == "A": best_A = (net, mu, sd)

# figure: one monsoon test week
k = int(np.argmax(Ht.sum((1, 2)) * (Ht.sum((1, 2)) > 0)))
net, mu, sd = best_A
fig, ax = plt.subplots(1, 4, figsize=(19, 4))
t, dc = test_pairs[k]
imgs = [(np.where(OBS[t], AC[t], np.nan), "Observed chlorophyll anomaly (log10)"),
        (np.where(OBS[t] & dc, AC[t], np.nan), "What the model sees (real cloud mask from another week)"),
        (np.where(ocean, mu[k], np.nan), "Clouds-as-masks reconstruction"), (np.where(ocean, sd[k], np.nan), "Predicted uncertainty")]
for a, (img, ti) in zip(ax, imgs):
    im = a.pcolormesh(lon, lat, img, cmap="viridis" if "uncert" in ti else "BrBG_r",
                      vmin=0 if "uncert" in ti else -0.6, vmax=0.4 if "uncert" in ti else 0.6, shading="auto")
    a.set_title(ti, fontsize=9); fig.colorbar(im, ax=a)
fig.suptitle(f"OceanWatch Phase 2: week of {TIME[t * 7]}"); fig.tight_layout(); fig.savefig(f"{W}/reconstruction.png", dpi=110)

# ---------------- F. one-week forecast: separate vs shared ----------------
LAG = 4
def F_inputs(t, which):
    ch = []
    if which in ("sst", "shared"): ch += [AS[t - k] for k in range(LAG)]
    if which in ("chl", "shared"):
        for k in range(LAG): ch += [np.where(OBS[t - k], AC[t - k], 0.0), OBS[t - k].astype(np.float32)]
    ang = 2 * np.pi * WOY[t] / 52
    ch += [np.full((H, Wd), np.sin(ang)), np.full((H, Wd), np.cos(ang)), ocean.astype(np.float32)]
    return np.stack(ch).astype(np.float32)

def train_F(which, seed, epochs=18, bs=16):
    g = np.random.default_rng(seed); torch.manual_seed(seed)
    tr = split["train"][split["train"] >= LAG]; tr = tr[tr + 1 < nw]
    outs = {"sst": [0], "chl": [1], "shared": [0, 1]}[which]
    net = UNet(F_inputs(tr[0], which).shape[0], 2); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = g.permutation(tr)
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]
            X = torch.tensor(P(np.stack([F_inputs(t, which) for t in b]))).float()
            Y = torch.tensor(P(np.stack([np.stack([AS[t + 1], np.nan_to_num(AC[t + 1])]) for t in b]))).float()
            M = torch.tensor(P(np.stack([np.stack([np.broadcast_to(ocean, (H, Wd)), OBS[t + 1]]) for t in b]))).float()
            mu, lv = net(X); nll = 0.5 * (lv + (Y - mu) ** 2 / lv.exp()) * M
            loss = sum(nll[:, o].sum() / M[:, o].sum().clamp(min=1) for o in outs)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return net.eval()

te = split["test"]; te = te[(te >= LAG) & (te + 1 < nw)]
F = {"persistence": dict(sst_rmse=float(np.sqrt(np.mean(((AS[te] - AS[te + 1])[:, ocean]) ** 2))),
                         chl_rmse=float(np.sqrt(np.mean((np.nan_to_num(AC[te]) - np.nan_to_num(AC[te + 1]))[OBS[te + 1] & OBS[te]] ** 2))))}
for which in ["sst", "chl", "shared"]:
    sr, cr = [], []
    for seed in range(3):
        net = train_F(which, seed)
        with torch.no_grad():
            mu = torch.cat([net(torch.tensor(P(np.stack([F_inputs(t, which) for t in te[k:k + 32]]))).float())[0]
                            for k in range(0, len(te), 32)]).numpy()[..., :H, :Wd]
        sr.append(float(np.sqrt(np.mean(((mu[:, 0] - AS[te + 1])[:, ocean]) ** 2))))
        cr.append(float(np.sqrt(np.mean(((mu[:, 1] - np.nan_to_num(AC[te + 1]))[OBS[te + 1]]) ** 2))))
    F[which] = dict(sst_rmse=dict(mean=float(np.mean(sr)), sd=float(np.std(sr))) if which != "chl" else None,
                    chl_rmse=dict(mean=float(np.mean(cr)), sd=float(np.std(cr))) if which != "sst" else None)
    log("F", which, F[which]); RES["F_forecast"] = F; save()
RES["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); save(); log("DONE")

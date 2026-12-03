# Phase 3: Storms (rapid intensification in the North Indian Ocean)

## Question (H5)

Cyclones such as Ockhi (2017), Amphan (2020) and Tauktae (2021) strengthened by 30 knots or more within a day, faster than forecasts expected, and fishers were caught at sea. Does knowing the **ocean state** (how warm the water ahead is, how long it has been warm, whether a marine heatwave is in place) improve the probability forecast of this rapid intensification (RI), beyond the usual atmosphere and storm features?

## Data (all free)

| Source | Use |
|---|---|
| IBTrACS v04, North Indian basin | 6-hourly best tracks, JTWC 1-minute winds, 1982 to 2025 |
| NOAA OISST v2.1 (0.5 deg) | SST at and ahead of the storm, Hobday climatology and heatwave threshold (1982 to 2011) |
| NCEP/NCAR Reanalysis 1 (daily means) | 200 to 850 hPa wind shear, 700 hPa humidity, upper-level wind |

**Target:** RI = intensity rise of at least 30 kt in the next 24 h, with the storm over water at both times (SHIPS-RII convention). Storms at 25 kt or more.

## Feature sets

| Set | Features |
|---|---|
| **base** (atmosphere + storm) | intensity, 12 h change, lat, lon, motion speed, distance to land, month, Arabian Sea / Bay of Bengal, deep-layer shear, RH700, 200 hPa zonal wind |
| **+SST** | SST of the water ahead (day before), empirical maximum potential intensity (DeMaria and Kaplan 1994), potential = MPI minus current intensity |
| **+ocean** | + SST anomaly ahead, marine-heatwave flag, share of the last 30 days above the heatwave threshold, 30-day mean anomaly, cold wake under the storm |

Position 24 h ahead is the best-track position (the "perfect track" assumption used in SHIPS development data); in operations it would be the official track forecast.

## Evaluation

- Temporal split: train 1982 to 2012, calibration 2013 to 2017 (Platt scaling), **test 2018 to 2025**.
- Logistic regression and gradient boosting; Brier skill vs climatology, AUROC, AUPRC, reliability diagram.
- **H5 test:** difference (+ocean minus base) with a 1,000-sample bootstrap **by storm**.
- Leave-one-season-out over all seasons, for more RI cases and for honest case-study forecasts.
- **Trust:** 90% intervals for the 24 h intensity change (split conformal, Mondrian by predicted RI risk, conformalized quantile regression), with coverage reported **on RI cases**, the cases that matter.
- Case studies: Ockhi 2017, Fani 2019, Amphan 2020, Tauktae 2021, Mocha 2023, Biparjoy 2023.

Code: `kaggle/storms.py` (Kaggle CPU; `OW_QUICK=1` runs a local smoke test on 2016 to 2021).

## Results

Full run on Kaggle CPU, IBTrACS v04r01: **3,133 six-hourly samples from 238 storms (1982 to 2025), 226 of them RI (7.2%)**. Train 2,037 (128 RI), calibration 428 (25 RI), test 2018 to 2025: 668 (73 RI).

### RI probability, test 2018 to 2025

| Model | Features | Brier skill vs climatology | AUROC | AUPRC |
|---|---|---|---|---|
| logistic | base | 0.053 | 0.789 | 0.298 |
| logistic | +SST | 0.074 | 0.781 | 0.293 |
| logistic | +ocean | 0.087 | 0.778 | 0.300 |
| **gradient boosting** | **base** | **0.196** | **0.839** | **0.459** |
| gradient boosting | +SST | 0.168 | 0.806 | 0.397 |
| gradient boosting | +ocean | 0.140 | 0.816 | 0.406 |

Storm bootstrap of the difference (+ocean minus base): logistic Brier skill +0.032 (95% CI -0.010 to +0.066); gradient boosting -0.053 (-0.157 to +0.045). Leave-one-season-out over all 44 seasons: -0.018 (-0.079 to +0.043).

**H5 is not supported with these features.** The best model uses atmosphere and storm features only (AUROC 0.84, Brier skill 0.20). Adding SST and heat-content proxies gives a small, non-significant gain for the linear model and makes the boosted model slightly worse (more features than 128 training RI cases can support). The most useful inputs are the recent intensity change, season, wind shear and upper-level wind; the 30-day warm persistence ahead of the storm is the most useful ocean feature (5th).

### Case studies (leave-one-season-out forecasts, mean P(RI) when RI actually began)

| Storm | RI starts | P(RI) base | P(RI) +ocean |
|---|---|---|---|
| Fani 2019 | 6 | 0.35 | 0.37 |
| Amphan 2020 | 6 | **0.60** | 0.48 |
| Tauktae 2021 | 6 | 0.34 | 0.33 |
| Mocha 2023 | 10 | 0.35 | **0.60** |
| Biparjoy 2023 | 8 | 0.04 | 0.13 |
| Ockhi 2017 | 0 | not RI by definition: JTWC shows steady strengthening of 20 to 25 kt per 24 h for three days (30 to 100 kt), never 30 kt in 24 h; the danger was sustained intensification, which a fixed RI threshold does not capture | |

Ocean state helped for Mocha and Biparjoy and hurt for Amphan: case by case it matters, on average it does not (yet). See `results/case_studies.png`.

### Trust: 90% intervals for the 24 h intensity change, test

| Method | Coverage, all | **Coverage on RI cases** | Width |
|---|---|---|---|
| split conformal | 86.2% | **42.5%** | 42.9 kt |
| Mondrian by predicted RI risk | 85.5% | 42.5% | 41.5 kt |
| conformalized quantile regression | 86.5% | 42.5% | 41.1 kt |
| CQR + Mondrian | 86.1% | 45.2% | 41.9 kt |

**The sharpest example yet of the pattern across all three projects:** close to the target overall, and less than half the target on the extreme cases that matter. RI cases are rare and their size is not predictable from these features, so no recalibration fixes it; the interval method has nothing to condition on. The fix has to come from better information, not better calibration.

### Limits and next step

- Ocean features here are **SST proxies only**. Rapid intensification depends on heat **below** the surface (depth of the 26 C isotherm, tropical cyclone heat potential), which needs Argo floats, altimetry (CMEMS) or an ocean reanalysis (HYCOM, GLORYS). That is the next experiment and the fair test of H5.
- NCEP daily means at 2.5 degrees are coarse for shear; ERA5 6-hourly at 0.25 degrees would be the operational-grade choice.
- 226 RI samples (about 60 independent RI episodes) is small; confidence intervals are wide.
- Perfect-track assumption: the position 24 h ahead is the observed one.

Files: `results/storms_results.json`, `results/case_studies.png`, `results/reliability.png`, `results/ri_samples.csv` (every sample with all features, for re-analysis).

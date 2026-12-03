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

(filled in after the Kaggle run)

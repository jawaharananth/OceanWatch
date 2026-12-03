# Phase 1: Heat (marine heatwaves in the North Indian Ocean)

## Questions

- How have marine heatwaves changed over the Arabian Sea and Bay of Bengal since 1982?
- Can they be forecast 1 to 4 weeks ahead better than simple baselines?
- Does a 90% uncertainty interval still hold **on heatwave pixels**, where it matters?

## Data

NOAA OISST v2.1 daily SST, 1 Jan 1982 to 12 Nov 2026 (16,387 days), 0.5 deg grid over 5S to 25N, 45E to 100E (4,997 ocean cells). Loaded per year from NOAA ERDDAP; **every day missing on ERDDAP is filled from NOAA NCEI**, and the loader stops with an error rather than reuse data. (A first run was discarded: a failed download silently reused the previous year, which made 2004 to 2007 look heatwave-free. The ERDDAP aggregate is also missing most of 1993 to 1997.)

Heatwave definition: Hobday et al. (2016), daily SST above the 90th percentile of the 1982 to 2011 climatology (11-day window).

## Results

### 1. Heatwave days have increased about seven-fold

| Period | Mean heatwave days per year (basin average) |
|---|---|
| 1982 to 1991 | **13.7** |
| 2015 to 2024 | **97.6** |
| Trend | **+23.7 days per decade** |

Record years: **2024 (205 days)**, 2023 (122), 2015 (117), 2020 (116), 2016 (109). El Nino years stand out (1998, 2010, 2015 to 2016, 2023 to 2024). 2025 is incomplete. See `results/mhw_climatology.png`.

### 2. Weekly SST anomaly forecasts, test 2020 to 2025 (354 weeks)

CRPS (lower is better) / Brier skill vs climatology for "heatwave next week" / heatwave AUROC:

| Lead | Climatology | Persistence | Damped persistence | **U-Net deep ensemble (5 members)** |
|---|---|---|---|---|
| 1 week | 0.474 / 0 / n.a. | 0.212 / 0.37 / 0.80 | 0.219 / 0.49 / 0.89 | **0.187 / 0.56 / 0.90** |
| 2 weeks | 0.476 / 0 / n.a. | 0.275 / 0.10 / 0.72 | 0.306 / 0.30 / 0.80 | **0.243 / 0.43 / 0.82** |
| 3 weeks | 0.477 / 0 / n.a. | 0.309 / -0.02 / 0.68 | 0.341 / 0.23 / 0.75 | **0.266 / 0.38 / 0.79** |
| 4 weeks | 0.478 / 0 / n.a. | 0.330 / -0.09 / 0.66 | 0.359 / 0.20 / 0.72 | **0.280 / 0.35 / 0.76** |

The ensemble beats every baseline at every lead. Its advantage grows with lead time: at 4 weeks persistence has no skill (Brier skill -0.09) while the ensemble keeps 0.35. Trained on 1982 to 2015 (183 minutes, Kaggle CPU), calibrated on 2016 to 2019.

### 3. Uncertainty: the guarantee breaks on heatwaves

90% split-conformal intervals for the weekly anomaly (scores normalised by the ensemble spread, so intervals already widen where the ensemble is unsure):

| Lead | Coverage, all pixels | **Coverage on heatwave pixels** | Mondrian (separate quantile if the pixel is in a heatwave now) on heatwave pixels | Width |
|---|---|---|---|---|
| 1 week | 90.8% | **85.0%** | 85.3% | 1.10 C |
| 2 weeks | 89.1% | **79.3%** | 79.0% | 1.37 C |
| 3 weeks | 88.6% | **76.8%** | 76.3% | 1.48 C |
| 4 weeks | 88.3% | **75.5%** | 74.9% | 1.55 C |

Overall coverage is close to the 90% target, but on heatwave pixels it falls to 75 to 85%, and further with lead time. Calibrating separately for pixels already in a heatwave does not help. A likely reason (not yet measured) is that the misses come from heatwave **onsets and intensifications**, which the current state cannot flag; splitting coverage by onset vs ongoing is the next check. This is the same failure as SepsisTrace (septic hours), Orbit to Leaf (stressed fields), Phase 3 (rapid intensification, 42%) and Phase 4 (monsoon): **guarantees hold on average and break on the extremes.**

## Files

`results/heat_results.json`, `results/mhw_climatology.png`, `results/skill.png`, `results/case_map.png`. Code: `kaggle/heat.py` (Kaggle CPU, about 3.5 hours).

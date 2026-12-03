# Phase 4: Products (fishing-zone advisories that know when to stay silent)

## Question (H4)

India's INCOIS issues potential fishing zone (PFZ) advisories from satellite SST and chlorophyll fronts. In the monsoon, clouds hide the ocean colour and advisories rest on weaker evidence. A wrong advisory costs a fisher a day of fuel. **Can a calibrated abstention rule remove most wrong advisories while keeping most right ones, with a guarantee on the wrong-advisory rate?**

## Data

- NOAA OISST v2.1 daily SST at 0.25 deg, averaged to MODIS 8-day periods.
- MODIS-Aqua 8-day chlorophyll-a, 4 km, every 3rd pixel block-averaged to 0.25 deg; real cloud gaps kept.
- 5S to 25N, 45E to 100E; January 2003 to May 2022. Train 2003 to 2014, calibration 2015 to 2017, **test 2018 to 2022**.

## Method

1. **Fronts:** gradient magnitude of SST and log chlorophyll (per 100 km); a front is above the 90th percentile for that calendar month (train years).
2. **Advisory candidate (INCOIS-style):** within 370 km of the coast, an SST front, and either a chlorophyll front within one cell or no colour data nearby (an SST-only advisory under cloud).
3. **Proxy truth:** the advisory is counted right if a front is still within one cell in the next 8-day period. This measures persistence of the ocean feature, not fish catch; open catch data does not exist for these coasts, so this is stated as a limitation.
4. **Reliability model:** gradient boosting on front strength, colour coverage now and before, chlorophyll, SST anomaly, season, distance to coast, front history.
5. **Risk control:** Learn-then-Test (Angelopoulos et al. 2021, fixed-sequence binomial tests) picks the threshold on calibration years so that the wrong rate among **issued** advisories is at most alpha with 95% confidence.
6. **Comparisons** at the same issue rate: a cloud rule (issue where colour coverage is highest), a front-strength rule, random.
7. **Hard subset:** does the guarantee hold in the cloudy south-west monsoon (June to September)? Fix: Mondrian thresholds per season.

## Products

- `bulletin.md`: zones for the last test period, nearest landing centre, distance and direction, reliability.
- **SeaVoice codes:** each zone as a 25-byte PFZ message (40-character text form) in the SeaVoice codec layout, ready for the boat-side pipeline to speak in Tamil.
- `bulletin_map.png`: SST, chlorophyll, issued vs withheld cells.
- `dashboard.html`: one self-contained page with the map, zone table, codes and the risk-coverage curve.

Code: `kaggle/products.py` (Kaggle CPU; `OW_QUICK=1` runs a local smoke test on 2019 to 2020).

## Results

(filled in after the Kaggle run)

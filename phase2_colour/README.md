# Phase 2: Colour (clouds as masks, one shared ocean state)

## Questions

- **H2, clouds as masks.** Ocean-colour satellites lose much of the Bay of Bengal and Arabian Sea to cloud, especially in the monsoon. The usual pipeline fills the gaps first and then trains as if the data were complete. Is it better to give the model the real cloud mask and let it learn where it did not see?
- **H1, one shared state.** Is one model of temperature and chlorophyll together better than separate models for each?

## Data

- MODIS-Aqua L3 daily chlorophyll-a (NASA, via NOAA PFEG ERDDAP), January 2003 to July 2022, every 12th 4-km pixel (0.5 degrees) over 5S to 25N, 45E to 100E. The **real** cloud gaps are kept.
- NOAA OISST v2.1 daily SST on the same area.
- Weekly composites; log10 chlorophyll and SST anomalies relative to a 2003 to 2016 weekly climatology.
- Train 2003 to 2016, calibration 2017 to 2018, test 2019 to 2022 (held out).

## Experiment R: reconstruction under real clouds (H2)

Observed pixels are hidden using the cloud mask of **another real week**, so the hidden values are known. Every method gets exactly the same hidden pixels. Same U-Net (mean and uncertainty), 3 seeds per variant:

| Variant | Training masks | Gap information | SST |
|---|---|---|---|
| **A** clouds as masks | real cloud shapes | mask channel | yes |
| B random masks | random blobs, same cloud amount | mask channel | yes |
| C interpolate first | real cloud shapes | gaps pre-filled, no mask | yes |
| D no SST | real cloud shapes | mask channel | no |

Baselines: climatology, last week's value, Gaussian interpolation from visible pixels.
Metrics on hidden pixels: RMSE, skill vs climatology, CRPS, **error by distance into the cloud gap**, and 90% conformal intervals with coverage overall and **on bloom pixels** (top 10% of anomalies).

Reading: A vs C tests H2 directly. A vs B tests whether the *shape* of real clouds matters. A vs D tests whether temperature helps fill in colour (a first look at H1).

## Experiment F: one-week forecast (H1)

Separate SST model, separate chlorophyll model, and one shared model with both inputs and both outputs; persistence as a baseline.

## Results

(filled in after the Kaggle run)

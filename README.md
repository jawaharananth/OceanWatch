# OceanWatch

**An uncertainty-aware model of the North Indian Ocean that forecasts marine heatwaves, blooms, fishing-zone fronts and sudden cyclone intensification, each with a calibrated probability, and abstains when it is out of its depth.**

Status (Dec 2026): all four phases built; full runs in progress on Kaggle. A first Phase 1 run was discarded after a data-loading bug was found (a failed download silently reused the previous year); the loader now fills every missing day from NOAA NCEI and fails loudly instead.

## Architecture

```
 L0 DATA (free)        OISST v2.1 SST (daily, 0.25 deg, 1982 on) · ocean colour chl-a L3 WITH real cloud gaps
                       altimetry SLA / currents (CMEMS DUACS) · ERA5 winds, heat flux, pressure
                       IBTrACS + IMD best tracks · INSAT-3D / MERGIR infrared · Argo (later)
 L1 TOKENISER          per-modality space-time patches on one grid; the missing-data mask is an input
                       (cloud means "not observed", never "zero")
 L2 MASKED MULTIMODAL  any-to-any transformer (4M / MultiMAE style); pretraining masks are the REAL
    ENCODER            cloud gaps plus random masks; it reconstructs every modality from the others
 L3 LATENT OCEAN STATE shared space-time representation of the basin
 L4 DYNAMICS           probabilistic latent roll-out, 1 to 10 weeks (ensemble / diffusion head)
 L5 HEADS              marine heatwave (Hobday) · chlorophyll anomaly / bloom · fishing-zone fronts
                       · cyclone rapid intensification (>= 30 kt in 24 h)
 L6 TRUST              conformal intervals per region and lead · calibration ON extremes, not just on
                       average · latent shift detector · abstain · skill vs persistence always reported
 L7 PRODUCTS           INCOIS-style probability bulletin · dashboard / API
                       · SeaVoice coded alerts -> spoken Tamil on the boat
```

## Hypotheses

| | |
|---|---|
| H1 | one shared multimodal ocean state beats separate per-task models |
| H2 | pretraining with real cloud gaps as masks beats interpolating gaps first |
| H3 | conformal coverage can be made to hold on extreme events, not only on average |
| H4 | abstention removes most wrong fishing-zone advisories |
| H5 | ocean state (heat content proxies) improves North Indian Ocean rapid-intensification forecasts |

## Phases

| Phase | Name | Delivers | Status |
|---|---|---|---|
| 1 | **Heat** | 44 years of OISST over the Arabian Sea and Bay of Bengal; Hobday heatwave climatology and trends; 1 to 4 week forecasts (climatology, persistence, damped persistence, U-Net deep ensemble); probabilistic skill; conformal intervals checked ON heatwave pixels | built, re-running |
| 2 | **Colour** | chlorophyll L3 with real cloud gaps; clouds-as-masks reconstruction (H2) and shared SST+colour forecast (H1) | built, running |
| 3 | **Storms** | RI forecasts from 238 storms (1982 to 2025): best AUROC 0.84 with atmosphere features; SST proxies did NOT help (H5 not supported without subsurface heat); 90% intervals cover only 42% of RI cases | done |
| 4 | **Products** | fishing-zone advisories with Learn-then-Test abstention: wrong rate 32% to 19.9%, 56% of wrong advisories removed, 85% of right kept; guarantee breaks in the monsoon (23%); bulletin spoken in Tamil by SeaVoice | done |

## Why the trust layer matters here

Heatwaves and rapid intensification are rare, and rare cases are exactly where guarantees break. In SepsisTrace a 90% guarantee held overall (93.9%) but fell to 68.4% on septic hours; in Orbit to Leaf it fell to about 55% on stressed fields in a new district. OceanWatch measures coverage on the extremes from day one.

## Author

A. Jawahar, B.Tech CSE (AI and ML), Sri Ramachandra Faculty of Engineering and Technology, Chennai.

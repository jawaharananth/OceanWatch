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

Full run on Kaggle CPU: 905 eight-day periods (Jan 2003 to May 2022), 7,228 coastal cells, 430,597 advisory candidates (train 273k, calibration 70k, test 88k). Colour was observed on only 44% of coastal cells: clouds are the normal case, not the exception.

**Clouds matter.** Advisories backed by an SST front alone (colour hidden by cloud) were right 56% of the time; with a colour front as well, 74%. Chance level (any coastal cell having a front at the same place the next period) is 12%, so both are far above chance.

**Reliability model:** test AUROC 0.81 for "will this front still be there next period?".

**Abstention with a guarantee** (test 2018 to 2022; without abstention 32.2% of advisories are wrong):

| Target alpha | Threshold | Issued | Wrong among issued (95% CI) | Wrong advisories removed | Right advisories kept |
|---|---|---|---|---|---|
| **0.20** | 0.50 | 72% | **19.9%** (18.7 to 21.0) | **56%** | **85%** |
| 0.25 | 0.36 | 85% | 25.1% (23.9 to 26.3) | 34% | 94% |
| 0.30 | 0.16 | 96% | 30.1% (28.8 to 31.6) | 10% | 99% |

The CI is a bootstrap over 8-day periods, because advisories in the same period are correlated.

Same issue rate as the model at alpha 0.20 (72%):

| Rule | Wrong among issued | Wrong removed | Right kept |
|---|---|---|---|
| **reliability model + Learn-then-Test** | **19.9%** | **56%** | **85%** |
| strongest SST fronts first | 23.6% | 48% | 81% |
| random | 32.3% | 28% | 72% |
| best colour coverage first | cannot reach 72% (too many ties at full coverage): at 91% issued it removes only 11% | | |

**The hard subset (south-west monsoon, June to September):**

| alpha 0.20 | Monsoon | Rest of year |
|---|---|---|
| one global threshold | **23.0% wrong (target broken)** | 17.8% |
| Mondrian: threshold per season | 22.1% (still above) | 18.5% |

Reading:

- **H4 partly supported.** The certified threshold removed 56% of wrong advisories while keeping 85% of right ones, better than ranking by front strength (48% / 81%) at the same issue rate.
- The guarantee held on average at alpha 0.20 and was met only to within a tenth of a point at 0.25 and 0.30: calibration years (2015 to 2017) and test years (2018 to 2022) are not exchangeable, and neighbouring cells are correlated, so the binomial certificate is slightly optimistic.
- **The same pattern as SepsisTrace and Orbit to Leaf:** the guarantee holds overall and breaks on the hard subset, here the cloudy monsoon (23% wrong against a 20% target). Per-season thresholds narrow the gap but do not close it; a monsoon-only model or more monsoon calibration data is the next step.
- Truth is persistence of the front, not fish catch. With catch logs from TN Fisheries this proxy should be replaced.

### The product, end to end

Last test period (8 days centred 13 May 2022): 541 candidate cells, **409 issued, 132 withheld**. Zones are kept only if they lie within 250 km of a listed Indian or Sri Lankan landing centre (the science above covers every coast in the region, including Somalia and Oman).

| # | Landing centre | Distance, direction | Depth (ETOPO1) | Reliability |
|---|---|---|---|---|
| 1 | Veraval | 71 km SE | 40 m | 0.78 |
| 2 | Rameswaram | 66 km SW | 100 m | 0.71 |
| 3 | Kanyakumari | 88 km W | 160 m | 0.73 |
| 4 | Colombo | 219 km SE | 2490 m | 0.60 |
| 5 | Chennai | 83 km S | 1500 m | 0.56 |
| 6 | Visakhapatnam | 141 km NE | 450 m | 0.55 |

Each zone becomes a 40-character SeaVoice code. `speak_bulletin.py` feeds the codes to the real SeaVoice boat-side pipeline (CRC decode, rules, template, verifier, spoken Tamil). All six pass the verifier, for example zone 3:

> மீன் கிடைக்க வாய்ப்புள்ள பகுதி: கரையிலிருந்து எண்பத்தி எட்டு கிலோமீட்டர், மேற்கு திசையில், ஆழம் சுமார் நூற்றி அறுபது மீட்டர்.

Files in `results/`: `products_results.json`, `bulletin.md`, `bulletin_map.png`, `risk_coverage.png`, `dashboard.html` (self-contained page), `spoken_zones.md`.

Limits: distance is measured from the landing centre, while the SeaVoice template says "from the shore"; at 0.25 deg the fronts are coarser than INCOIS's 1 to 4 km products; and the truth is front persistence, not catch.


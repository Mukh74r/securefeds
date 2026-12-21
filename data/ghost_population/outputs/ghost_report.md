# The Ghost Population — Sampling-Bias Correction & Ecological Intelligence

Mission directive: **Discover what is truly disappearing, not merely what is no longer being detected.**

## 1. What we did

- Cleaned the six supplementary CSV files and removed duplicate, mixed-case and impossible values.
- Used only CAL sites (sites in `reference_occupancy.csv`) to fit and validate the model.
- Treated BLIND sites as unlabelled and inferred their occupancy from survey data only.
- Corrected for imperfect detection and false positives that depend on effort, weather, modality, firmware, time of day and species detectability.
- Modelled occupancy as four connected periods (W0 to W3), including extinction and colonisation.
- Estimated uncertainty with parameter draws from the fitted model.
- Optimised field verification with exact dynamic programming under the 30-unit budget and at least two sites per region.

## 2. Data quality fixes

- duplicate survey rows removed: **104**
- active minutes out of range fixed: **34**
- condition index out of range fixed: **110**
- missing condition values imputed later: **421**
- missing active minutes: **57**
- duplicate habitat rows removed: **12**
- habitat values out of range fixed: **15**
- missing habitat values imputed: **44**
- reported detection true false values mapped: **213**
- missing reported detection values: **4799**
- model score out of range clipped: **200**
- negative event counts fixed: **138**
- duplicate detector rows removed: **1037**
- conflicting detector duplicates: **0**
- text values normalised: **13562**
- detector rows with no effort excluded: **5190**
- detector rows missing flag with effort excluded: **269**
- informative detector rows: **52141**

Sites: 120 (60 CAL, 60 BLIND). Species: 10. Waves: W0, W1, W2, W3. Site-species-wave units: 4800.

## 3. Model validation on CAL sites

5-fold cross-validation grouped by CAL site (2400 held-out units).

| Metric | Bias-corrected model | Naive detections |
|---|---|---|
| AUC | 0.9687 | 0.746 |
| Brier score (lower is better) | 0.0691 | 0.255 |
| Log loss (lower is better) | 0.2253 | 5.2844 |
| Mean predicted | 0.4876 | 0.6771 |
| Mean observed | 0.4971 | 0.4971 |

Local loss detection at probability >= 0.5: true losses = 101, predicted = 88, precision = 0.75, recall = 0.6535, F1 = 0.6984. Naive detections get precision = 0.395 and recall = 0.4653.

| Wave | True occupancy (CAL) | Corrected occupancy (CAL) | Naive presence rate |
|---|---|---|---|
| W0 | 0.5167 | 0.5084 | 0.6667 |
| W1 | 0.525 | 0.5093 | 0.675 |
| W2 | 0.4817 | 0.4723 | 0.695 |
| W3 | 0.465 | 0.4603 | 0.6717 |

## 4. Sampling bias: naive trends vs corrected trends

| Wave | Raw detections | Active minutes | Detections per 100 min | F2 share | Naive presence | Corrected occupancy (BLIND) |
|---|---|---|---|---|---|---|
| W0 | 2304 | 152839.0 | 1.507 | 0.0 | 0.6767 | 0.5558 |
| W1 | 2051 | 154351.0 | 1.329 | 0.0 | 0.6742 | 0.5536 |
| W2 | 2044 | 106739.0 | 1.915 | 0.556 | 0.7108 | 0.4946 |
| W3 | 1741 | 105404.0 | 1.652 | 0.556 | 0.6592 | 0.4712 |

From W0 to W3 raw detections changed by -24.44%, while active survey effort changed by -31.04% and firmware changed from F1 to F2 on many sites. The bias-corrected occupancy change on BLIND sites is -0.0845 (from 0.5558 to 0.4712).

## 5. Regional priorities (BLIND sites, independent of hidden labels)

| Rank | Region | Occupancy W0 | Occupancy W3 | Change (90% interval) | Expected conservation loss | Uncertainty | Priority score | Genuine losses | Misleading declines | Hidden losses |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | CENTRAL | 0.5876 | 0.4436 | -0.144 [-0.1699, -0.119] | 129.8129 | 124.6557 | 192.1407 | 51 | 1 | 15 |
| 2 | NORTH | 0.536 | 0.4643 | -0.0718 [-0.1097, -0.032] | 88.8287 | 125.824 | 151.7407 | 29 | 9 | 7 |
| 3 | SOUTH | 0.5436 | 0.5058 | -0.0378 [-0.0602, -0.0171] | 85.7655 | 96.2392 | 133.8851 | 33 | 0 | 19 |

Priority score = expected conservation-weighted loss + 0.5 x loss uncertainty. Conservation weights come from `species.csv` (1 to 4).

## 6. Genuine local losses (top BLIND candidates)

| Site | Region | Species | Weight | P(loss) | Occupancy W0 | Occupancy W3 | Naive W0 -> W3 |
|---|---|---|---|---|---|---|---|
| SITE-096 | SOUTH | SP07 | 4 | 0.97431 | 0.998193 | 0.023923 | 1 -> 0 |
| SITE-067 | SOUTH | SP07 | 4 | 0.970299 | 0.998879 | 0.028614 | 1 -> 0 |
| SITE-117 | CENTRAL | SP07 | 4 | 0.96952 | 0.978337 | 0.008995 | 1 -> 0 |
| SITE-005 | CENTRAL | SP07 | 4 | 0.968544 | 0.999566 | 0.031036 | 1 -> 0 |
| SITE-098 | CENTRAL | SP07 | 4 | 0.958284 | 0.983201 | 0.025291 | 1 -> 1 |
| SITE-100 | CENTRAL | SP07 | 4 | 0.949298 | 0.999739 | 0.050452 | 1 -> 1 |
| SITE-031 | SOUTH | SP07 | 4 | 0.948593 | 0.998288 | 0.049777 | 1 -> 1 |
| SITE-093 | NORTH | SP07 | 4 | 0.93893 | 0.99891 | 0.060044 | 1 -> 0 |
| SITE-062 | NORTH | SP07 | 4 | 0.893441 | 0.999942 | 0.106507 | 1 -> 0 |
| SITE-113 | CENTRAL | SP07 | 4 | 0.893028 | 0.999664 | 0.106669 | 1 -> 0 |
| SITE-022 | CENTRAL | SP07 | 4 | 0.87109 | 0.993967 | 0.123612 | 1 -> 0 |
| SITE-065 | SOUTH | SP07 | 4 | 0.815547 | 0.967959 | 0.157637 | 1 -> 1 |
| SITE-109 | NORTH | SP07 | 4 | 0.762786 | 0.956057 | 0.197431 | 1 -> 1 |
| SITE-116 | CENTRAL | SP07 | 4 | 0.685099 | 0.695229 | 0.014043 | 1 -> 0 |
| SITE-038 | CENTRAL | SP07 | 4 | 0.635243 | 0.999939 | 0.364718 | 1 -> 0 |
| SITE-015 | NORTH | SP04 | 4 | 0.619223 | 0.998795 | 0.379923 | 1 -> 0 |
| SITE-099 | SOUTH | SP07 | 4 | 0.609166 | 0.730186 | 0.162275 | 1 -> 1 |
| SITE-001 | CENTRAL | SP07 | 4 | 0.577121 | 0.999954 | 0.42285 | 1 -> 1 |
| SITE-041 | CENTRAL | SP07 | 4 | 0.559042 | 0.996716 | 0.439047 | 1 -> 0 |
| SITE-102 | CENTRAL | SP07 | 4 | 0.510024 | 0.999783 | 0.489835 | 1 -> 1 |

Total genuine loss candidates on BLIND sites: **113**. Hidden losses (naive detections did not show a disappearance): **41**.

## 7. Misleading declines (apparent loss caused by sampling bias)

| Site | Region | Species | P(loss) | Occupancy W3 | Naive count W0 -> W3 | Corrected change |
|---|---|---|---|---|---|---|
| SITE-062 | NORTH | SP06 | 0.197773 | 0.802226 | 4 -> 0 | -0.197771 |
| SITE-102 | CENTRAL | SP08 | 0.152787 | 0.847158 | 3 -> 0 | -0.152448 |
| SITE-049 | NORTH | SP02 | 0.072751 | 0.900782 | 3 -> 0 | -0.039322 |
| SITE-059 | NORTH | SP10 | 0.195166 | 0.792155 | 3 -> 0 | -0.158596 |
| SITE-026 | NORTH | SP08 | 0.186924 | 0.812047 | 2 -> 0 | -0.182203 |
| SITE-043 | NORTH | SP08 | 0.163863 | 0.836045 | 2 -> 0 | -0.163317 |
| SITE-050 | NORTH | SP02 | 0.117308 | 0.871951 | 2 -> 0 | -0.041925 |
| SITE-050 | NORTH | SP04 | 0.021651 | 0.910843 | 1 -> 0 | 0.541549 |
| SITE-077 | NORTH | SP08 | 0.044602 | 0.949167 | 1 -> 0 | 0.062713 |
| SITE-114 | NORTH | SP02 | 0.101873 | 0.853906 | 1 -> 0 | 0.154073 |

Total misleading declines on BLIND sites: **10**. These look like local disappearances in raw detections, but the corrected model finds the species is still likely present.

## 8. Field verification plan

Budget: 30 units. Used: 30 units (18 BLIND sites). Remaining: 0. At least 2 sites per region: {'CENTRAL': 7, 'NORTH': 5, 'SOUTH': 6}.

| Site | Region | Cost | Priority value | Top targets |
|---|---|---|---|---|
| SITE-100 | CENTRAL | 4 | 17.2306 | SP07 (0.949), SP01 (0.805), SP09 (0.946) |
| SITE-113 | CENTRAL | 3 | 16.8146 | SP07 (0.893), SP01 (0.849), SP09 (0.39) |
| SITE-073 | CENTRAL | 3 | 14.2912 | SP04 (0.445), SP01 (0.991), SP09 (0.993) |
| SITE-040 | CENTRAL | 1 | 11.0087 | SP09 (0.551), SP05 (0.884), SP08 (0.494) |
| SITE-001 | CENTRAL | 2 | 10.2078 | SP07 (0.577), SP01 (0.5), SP03 (0.67) |
| SITE-041 | CENTRAL | 1 | 9.9812 | SP07 (0.559), SP09 (0.489), SP03 (0.683) |
| SITE-074 | CENTRAL | 1 | 5.6354 | SP01 (0.998), SP06 (0.766), SP05 (0.104) |
| SITE-015 | NORTH | 2 | 12.4054 | SP04 (0.619), SP01 (0.407), SP03 (0.938) |
| SITE-114 | NORTH | 1 | 12.1952 | SP07 (0.424), SP01 (0.645), SP05 (0.69) |
| SITE-062 | NORTH | 1 | 10.1039 | SP07 (0.893), SP05 (0.925), SP03 (0.365) |
| SITE-004 | NORTH | 1 | 5.7961 | SP01 (0.506), SP03 (0.254), SP05 (0.099) |
| SITE-026 | NORTH | 1 | 5.0312 | SP09 (0.342), SP03 (0.268), SP08 (0.187) |
| SITE-072 | SOUTH | 3 | 14.0966 | SP01 (0.708), SP04 (0.372), SP09 (0.931) |
| SITE-031 | SOUTH | 2 | 13.2175 | SP07 (0.949), SP05 (0.739), SP08 (0.885) |
| SITE-096 | SOUTH | 1 | 8.0322 | SP07 (0.974), SP03 (0.969), SP01 (0.157) |
| SITE-088 | SOUTH | 1 | 7.6564 | SP09 (0.449), SP08 (0.69), SP03 (0.989) |
| SITE-009 | SOUTH | 1 | 6.4242 | SP09 (0.975), SP03 (0.781), SP07 (0.06) |
| SITE-099 | SOUTH | 1 | 6.1234 | SP07 (0.609), SP04 (0.042), SP01 (0.056) |

## 9. Reproduce offline

```bash
.venv/bin/python scripts/ghost_population.py
```

The script writes all outputs to `data/ghost_population/outputs/`. No network access is needed.

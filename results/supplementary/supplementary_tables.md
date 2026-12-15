### Supplementary Table S1. Missing data per input covariate (1,129 patients)

| Covariate | n missing | % missing |
|---|---|---|
| HPV/P16 +Ve | 916 | 81.1 |
| Age | 0 | 0.0 |
| Gender | 0 | 0.0 |
| Smoking status | 0 | 0.0 |
| Smoking Pack-Years | 0 | 0.0 |
| Tumor site group | 0 | 0.0 |
| T Stage | 0 | 0.0 |
| N Stage | 0 | 0.0 |
| Chemotherapy | 0 | 0.0 |
| Postop RT vs. Definitive RT | 0 | 0.0 |
| Pre-RT dental extractions | 0 | 0.0 |
| Mandible volume (cc) | 0 | 0.0 |
| V5Gy | 0 | 0.0 |
| D99.5% | 0 | 0.0 |
| V10Gy | 0 | 0.0 |
| V15Gy | 0 | 0.0 |
| V20Gy | 0 | 0.0 |
| V25Gy | 0 | 0.0 |
| V30Gy | 0 | 0.0 |
| V35Gy | 0 | 0.0 |
| V40Gy | 0 | 0.0 |
| V45Gy | 0 | 0.0 |
| V50Gy | 0 | 0.0 |
| V55Gy | 0 | 0.0 |
| V60Gy | 0 | 0.0 |
| V65Gy | 0 | 0.0 |
| V70Gy | 0 | 0.0 |
| V75Gy | 0 | 0.0 |
| V80Gy | 0 | 0.0 |
| D0.5% | 0 | 0.0 |
| D1% | 0 | 0.0 |
| D2% | 0 | 0.0 |
| D3% | 0 | 0.0 |
| D5% | 0 | 0.0 |
| D10% | 0 | 0.0 |
| D15% | 0 | 0.0 |
| D20% | 0 | 0.0 |
| D25% | 0 | 0.0 |
| D30% | 0 | 0.0 |
| D35% | 0 | 0.0 |
| D40% | 0 | 0.0 |
| D45% | 0 | 0.0 |
| D50% | 0 | 0.0 |
| D55% | 0 | 0.0 |
| D60% | 0 | 0.0 |
| D65% | 0 | 0.0 |
| D70% | 0 | 0.0 |
| D75% | 0 | 0.0 |
| D80% | 0 | 0.0 |
| D85% | 0 | 0.0 |
| D90% | 0 | 0.0 |
| D95% | 0 | 0.0 |
| D97% | 0 | 0.0 |
| D98% | 0 | 0.0 |
| D99% | 0 | 0.0 |

### Supplementary Table S2. Decision-curve net benefit at 10%, 20% and 30% thresholds (cross-fitted pooled judging)

| Model | Horizon (months) | NB at 10% | NB at 20% | NB at 30% |
|---|---|---|---|---|
| Reference model | 24 | 0.044 | 0.008 | 0.004 |
| Reference model | 60 | 0.105 | 0.057 | 0.019 |
| Fixed-penalty control | 24 | 0.040 | 0.009 | 0.001 |
| Fixed-penalty control | 60 | 0.102 | 0.050 | 0.021 |
| Selection within training sets | 24 | 0.046 | 0.011 | 0.003 |
| Selection within training sets | 60 | 0.105 | 0.061 | 0.024 |
| Selection leakage | 24 | 0.047 | 0.013 | 0.006 |
| Selection leakage | 60 | 0.108 | 0.066 | 0.030 |
| Preprocessing leakage | 24 | 0.045 | 0.008 | 0.004 |
| Preprocessing leakage | 60 | 0.104 | 0.057 | 0.019 |
| Fixed-penalty control + subgroup terms | 24 | 0.040 | 0.007 | -0.000 |
| Fixed-penalty control + subgroup terms | 60 | 0.102 | 0.050 | 0.019 |
| Composite pipeline | 24 | 0.047 | 0.013 | 0.006 |
| Composite pipeline | 60 | 0.108 | 0.066 | 0.030 |
| Fixed window, complete case | 24 | 0.042 | 0.013 | -0.000 |
| Fixed window, complete case | 60 | 0.137 | 0.080 | 0.042 |
| Fixed window, censored as event-free | 24 | 0.032 | 0.002 | -0.003 |
| Fixed window, censored as event-free | 60 | 0.073 | 0.027 | 0.007 |
| Endpoint threshold ≥ 2 | 24 | 0.034 | 0.002 | -0.006 |
| Endpoint threshold ≥ 2 | 60 | 0.110 | 0.060 | 0.026 |
| Endpoint threshold ≥ 3 | 24 | 0.013 | -0.006 | -0.007 |
| Endpoint threshold ≥ 3 | 60 | 0.071 | 0.035 | 0.012 |
| Stepwise selection | 24 | - | - | - |
| Stepwise selection | 60 | - | - | - |

### Supplementary Table S3. Band sensitivity: share of intervals strictly inside the band, per judging unit

Slope-interval condition only; the ICI condition of Section 2.4 is unchanged by the band and is not restated here.

**Table 3 side (cross-fitted pooled judging; median of the 10 bootstrapped repeats' bounds)**

| Model | Horizon (months) | Slope interval [2.5%, 97.5%] | In (0.6, 1.5) | In (0.7, 1.3) |
|---|---|---|---|---|
| Reference model | 24 | 0.885, 1.473 | yes | no |
| Reference model | 60 | 0.915, 1.449 | yes | no |
| Fixed-penalty control | 24 | 0.525, 0.945 | no | no |
| Fixed-penalty control | 60 | 0.553, 0.925 | no | no |
| Selection within training sets | 24 | 0.703, 1.225 | yes | yes |
| Selection within training sets | 60 | 0.713, 1.169 | yes | yes |
| Selection leakage | 24 | 0.773, 1.288 | yes | yes |
| Selection leakage | 60 | 0.764, 1.234 | yes | yes |
| Preprocessing leakage | 24 | 0.895, 1.504 | no | no |
| Preprocessing leakage | 60 | 0.92, 1.469 | yes | no |
| Fixed-penalty control + subgroup terms | 24 | 0.509, 0.918 | no | no |
| Fixed-penalty control + subgroup terms | 60 | 0.517, 0.887 | no | no |
| Composite pipeline | 24 | 0.774, 1.29 | yes | yes |
| Composite pipeline | 60 | 0.765, 1.235 | yes | yes |
| Fixed window, complete case | 24 | 0.363, 0.764 | no | no |
| Fixed window, complete case | 60 | 0.483, 0.815 | no | no |
| Fixed window, censored as event-free | 24 | 0.343, 0.754 | no | no |
| Fixed window, censored as event-free | 60 | 0.475, 0.807 | no | no |
| Endpoint threshold ≥ 2 | 24 | 0.441, 0.782 | no | no |
| Endpoint threshold ≥ 2 | 60 | 0.476, 0.816 | no | no |
| Endpoint threshold ≥ 3 | 24 | 0.387, 0.748 | no | no |
| Endpoint threshold ≥ 3 | 60 | 0.432, 0.814 | no | no |

**Table 4 side (share of units meeting the slope-interval condition)**

| Base model | Repair | Horizon | Unit | n | In (0.6, 1.5) | In (0.7, 1.3) |
|---|---|---|---|---|---|---|
| Fixed-penalty control | Unrepaired | 24 | draws (168 events) | 200 | 0% | 0% |
| Fixed-penalty control | Unrepaired | 24 | splits (about 50 events) | 300 | 3% | 0% |
| Fixed-penalty control | Unrepaired | 24 | 30% subsets (about 50 events) | 2000 | 2% | 0% |
| Fixed-penalty control | Unrepaired | 60 | draws (168 events) | 200 | 0% | 0% |
| Fixed-penalty control | Unrepaired | 60 | splits (about 50 events) | 300 | 4% | 0% |
| Fixed-penalty control | Unrepaired | 60 | 30% subsets (about 50 events) | 2000 | 2% | 0% |
| Fixed-penalty control | Affine recalibration | 24 | draws (168 events) | 200 | 38% | 0% |
| Fixed-penalty control | Affine recalibration | 24 | splits (about 50 events) | 300 | 0% | 0% |
| Fixed-penalty control | Affine recalibration | 24 | 30% subsets (about 50 events) | 2000 | 0% | 0% |
| Fixed-penalty control | Affine recalibration | 60 | draws (168 events) | 200 | 56% | 0% |
| Fixed-penalty control | Affine recalibration | 60 | splits (about 50 events) | 300 | 0% | 0% |
| Fixed-penalty control | Affine recalibration | 60 | 30% subsets (about 50 events) | 2000 | 0% | 0% |
| Fixed-penalty control | Spline recalibration | 24 | draws (168 events) | 200 | 34% | 4% |
| Fixed-penalty control | Spline recalibration | 24 | splits (about 50 events) | 300 | 0% | 0% |
| Fixed-penalty control | Spline recalibration | 24 | 30% subsets (about 50 events) | 2000 | 0% | 0% |
| Fixed-penalty control | Spline recalibration | 60 | draws (168 events) | 200 | 57% | 18% |
| Fixed-penalty control | Spline recalibration | 60 | splits (about 50 events) | 300 | 3% | 0% |
| Fixed-penalty control | Spline recalibration | 60 | 30% subsets (about 50 events) | 2000 | 0% | 0% |
| Reference model | Unrepaired | 24 | draws (168 events) | 200 | 68% | 0% |
| Reference model | Unrepaired | 24 | splits (about 50 events) | 300 | 1% | 0% |
| Reference model | Unrepaired | 24 | 30% subsets (about 50 events) | 2000 | 0% | 0% |
| Reference model | Unrepaired | 60 | draws (168 events) | 200 | 80% | 0% |
| Reference model | Unrepaired | 60 | splits (about 50 events) | 300 | 2% | 0% |
| Reference model | Unrepaired | 60 | 30% subsets (about 50 events) | 2000 | 0% | 0% |
| Reference model | Affine recalibration | 24 | draws (168 events) | 200 | 93% | 35% |
| Reference model | Affine recalibration | 24 | splits (about 50 events) | 300 | 1% | 0% |
| Reference model | Affine recalibration | 24 | 30% subsets (about 50 events) | 2000 | 0% | 0% |
| Reference model | Affine recalibration | 60 | draws (168 events) | 200 | 92% | 52% |
| Reference model | Affine recalibration | 60 | splits (about 50 events) | 300 | 4% | 0% |
| Reference model | Affine recalibration | 60 | 30% subsets (about 50 events) | 2000 | 1% | 0% |
| Reference model | Spline recalibration | 24 | draws (168 events) | 200 | 16% | 6% |
| Reference model | Spline recalibration | 24 | splits (about 50 events) | 300 | 1% | 0% |
| Reference model | Spline recalibration | 24 | 30% subsets (about 50 events) | 2000 | 1% | 0% |
| Reference model | Spline recalibration | 60 | draws (168 events) | 200 | 58% | 20% |
| Reference model | Spline recalibration | 60 | splits (about 50 events) | 300 | 4% | 0% |
| Reference model | Spline recalibration | 60 | 30% subsets (about 50 events) | 2000 | 10% | 0% |

### Supplementary Table S4. Second dataset: pipeline transfer (defect variants vs reference model)

| Endpoint | n | Reference C (mean) | 95% interval | Selection-leakage delta | 95% interval | Preprocessing delta | 95% interval |
|---|---|---|---|---|---|---|---|
| OS | 200 | 0.745 | 0.689–0.796 | 0.0039 | -0.0025-0.0128 | 0.0025 | -0.0006-0.0018 |
| LC | 195 | 0.645 | 0.382–0.759 | 0.0117 | -0.1061-0.1736 | -0.0023 | -0.0580-0.0415 |
| RC | 192 | 0.656 | 0.417–0.783 | 0.0042 | -0.0671-0.1479 | 0.0072 | -0.0269-0.1551 |
| DC | 199 | 0.661 | 0.437–0.773 | -0.0040 | -0.1223-0.1259 | -0.0002 | -0.0539-0.0625 |

### Supplementary Table S5. Cohort-size experiment, per size (reference model, 60 months)

| Size (patients) | Events (median) | Evaluable | Discrimination | Slope (unrepaired) | Pass, unrepaired | Pass, affine | Fallback repeats |
|---|---|---|---|---|---|---|---|
| 150 | 22 | 17 | 0.625 | 0.22 | - | - | 24 |
| 200 | 30 | 28 | 0.66 | 0.681 | 0% | - | 39 |
| 300 | 46 | 99 | 0.692 | 0.898 | 2% | 0% | 18 |
| 500 | 75 | 100 | 0.714 | 1.087 | 8% | 16% | 0 |
| 800 | 118 | 100 | 0.71 | 1.089 | 44% | 67% | 0 |
| 1129 | 168 | 100 | 0.715 | 1.129 | 81% | 99% | 0 |

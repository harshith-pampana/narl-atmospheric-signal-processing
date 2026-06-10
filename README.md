# Atmospheric Turbulence Signal Processing and Eddy Covariance Analysis
### National Atmospheric Research Laboratory (NARL), Gadanki
**Weather and Climate Research Group (WCRG)**

---

## Overview

This repository contains the complete Python analysis pipeline developed during a research internship at NARL Gadanki. The code processes 15 days of high-frequency sonic anemometer data (May 2015) to evaluate four atmospheric signal preprocessing methods and compute eddy covariance fluxes.

The analysis covers comparative evaluation of **Mean Removal**, **Linear Detrending**, **Running Mean**, and **Autoregressive Filter** methods using ogive analysis and spectral filter benchmarking as diagnostic tools.

---

## Dataset

| Property | Value |
|---|---|
| Instrument | CR3000 Campbell Scientific Sonic Anemometer |
| Period | 11 May 2015 to 26 May 2015 (15 days) |
| Sampling Rate | 1 Hz (1 sample per second) |
| Total Valid Samples | 1,295,762 |
| File Format | TOA5 (.txt) |

**Variables:** `Ux` (u), `Uy` (v), `Uz` (w), `co2`, `h2o`, `Ts`, `press`

> **Note:** The raw data file (~232 MB) is not included in this repository as it is proprietary field measurement data belonging to NARL Gadanki. To run this code, the data file path must be updated in Section 2 of the script.

---

## What the Code Does — 20 Sections

| Section | Description |
|---|---|
| 1 | Library imports |
| 2 | Data loading (CR3000 TOA5 format) |
| 3 | Timestamp fixing, data cleaning, outlier removal |
| 4 | Raw signal plot — full 15 days |
| 5 | Averaging window definition and first block extraction |
| 6 | Mean Removal (MR) — first 30-minute block |
| 7 | Linear Detrending (LDT) — first 30-minute block |
| 8 | Running Mean (RM) — first 30-minute block |
| 9 | Autoregressive Filter (AR) — first 30-minute block |
| 10 | All four methods — detailed comparison — first block |
| 11 | Block-wise processing — full 15 days — all four methods |
| 12 | Reynolds condition verification — u, v, w |
| 13 | Ogive function definition |
| 14 | Ogive analysis — all four methods — multiple averaging windows |
| 15 | Optimal averaging window — scientific conclusion |
| 16 | Spectral filter definition |
| 17 | Spectral filter comparison — all four methods |
| 18 | Summary and conclusions |
| 19 | Eddy covariance — Reynolds decomposition and fluxes |
| 20 | Diurnal composite of all four fluxes |

---

## Key Scientific Results

- **Optimal averaging window: 30 minutes** — all four methods produce nearly overlapping ogive curves, confirming stationarity within 30-minute blocks
- **Below 30 min:** signal is non-stationary; ogive curves diverge significantly between methods
- **Above 60 min:** mesoscale contamination enters the analysis window for all methods
- **Best preprocessing method: Linear Detrending (LDT)** — removes mean and linear drift without introducing spectral notches; no tunable parameter required
- **No complete ogive plateau** observed for any tested window, consistent with persistent mesoscale variability at the NARL Gadanki site
- **Diurnal composite** confirms physically expected solar-driven flux patterns across all four eddy covariance fluxes

---

## Requirements

```
numpy
pandas
matplotlib
scipy
```

Install with:
```bash
pip install numpy pandas matplotlib scipy
```

---

## How to Run

1. Clone this repository
2. Update the `FILE_PATH` variable in Section 2 of `Final_code.py` to point to your local copy of the data file
3. Run the script in VS Code using the `# %%` cell markers to execute section by section, or run the full script at once

```bash
python Final_code.py
```

---

## Documentation

A complete analytical documentation PDF (`76.pdf`) is included in this repository. It covers every section of the code with full formula derivations, term definitions, graph descriptions, and scientific conclusions.

---

## References

- Moncrieff et al. (2004) — Averaging, detrending and filtering of eddy covariance time series. *Handbook of Micrometeorology*, Kluwer Academic Publishers, pp. 7–31.
- Kaimal and Finnigan (1994) — *Atmospheric Boundary Layer Flows*. Oxford University Press.
- Foken et al. (2004) — Post-field data quality control. *Handbook of Micrometeorology*, pp. 181–208.
- Donateo et al. (2017) — Boundary-Layer Meteorology. Spectral filter framework reference.
- Stull (1988) — *An Introduction to Boundary Layer Meteorology*. Kluwer Academic Publishers.

---

## Author

**Harshith Pampana**
Research Intern — Weather and Climate Research Group (WCRG)
National Atmospheric Research Laboratory (NARL), Gadanki
*May–June 2025*

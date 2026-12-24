# Standalone AI versus radiologists for breast cancer detection on mammography

Data and analysis code for the systematic review and meta-analysis:

> Barshan AD, Rina AS, Akter T, Nahar N, Al Masud A. *Accuracy of Standalone Artificial Intelligence Versus Radiologists for Breast Cancer Detection on Screening and Diagnostic Mammography: A Systematic Review and Comparative Meta-Analysis.* [Journal, year, DOI to be added on publication.]

## About the study

The review compares standalone artificial intelligence (AI) with radiologists reading the same digital mammograms, in studies published from January 2015 to December 2025. Fifteen studies (16 cohorts) were included and analysed in two separate meta-analyses, grouped by how participants were sampled:

- **Meta-analysis A, screening cohorts:** 8 cohorts from 7 studies.
- **Meta-analysis B, selected case sets:** 7 studies.

One prospective screen-positive cohort (Dembrower 2023) is reported separately and is not pooled.

Running one script on the extraction dataset reproduces every pooled estimate reported in the manuscript.

## Files

| File | Description |
|---|---|
| `extraction_dataset.csv` | Paired 2×2 counts (TP, FP, FN, TN) for standalone AI and radiologists in each included study, with the source of every cell (manuscript Supplementary Table S2) |
| `analysis.py` | Computes study-level accuracy, pooled accuracy by reader, ratios of AI to radiologist sensitivity and specificity, all sensitivity analyses and Deeks' test |
| `requirements.txt` | Python packages needed to run the script |
| `results/` | Output written by `analysis.py`, created on the first run |

## How to run

Requires Python 3.9 or later.

```bash
pip install -r requirements.txt
python analysis.py
```

The script reads `extraction_dataset.csv` from the same folder and writes four files to `results/`:

| Output | Content | Manuscript |
|---|---|---|
| `study_level_estimates.csv` | Sensitivity, specificity and AI to radiologist ratios for each study | Figures 2, 3, 5 and 6; Supplementary Tables S3 and S4 |
| `pooled_accuracy_by_reader.csv` | Bivariate pooled sensitivity and specificity with 95% CI, prediction interval, I², τ² and ρ | Tables 4 and 5; Figure 4 |
| `ratio_analyses.csv` | Pooled ratios with 95% CI, prediction interval, p value, I² and τ², including every sensitivity analysis | Tables 4 and 5; Supplementary Table S5 |
| `summary.txt` | Printed summary, the Dembrower 2023 ratios, Deeks' test and a check against the published values | Results |

It runs in a few seconds.

## Data dictionary

| Column | Meaning |
|---|---|
| `pair_id` | Identifier joining an AI row to its radiologist row. A row used in two comparisons lists both identifiers, separated by `;` (Kühl 2024 and Salim 2020 radiologists) |
| `study` | First author and year |
| `meta_analysis` | `A`, screening cohorts; `B`, selected case sets; `A-SA`, prospective screen-positive cohort reported separately and not pooled |
| `cohort` | Programme or setting, with recruitment years where reported |
| `reader` | `AI` or `Radiologist` |
| `role` | How the row is used: primary analysis, operating point, sensitivity comparison only, or sensitivity analysis |
| `tp`, `fp`, `fn`, `tn` | True-positive, false-positive, false-negative and true-negative counts |
| `threshold_basis` | How the AI operating threshold was set |
| `comparator` | Radiologist comparator as reported |
| `unit` | Unit of analysis: examination, screening episode, woman or breast |
| `paired` | Whether AI and radiologists read the same cases |
| `derivation` | How counts were obtained where they were not reported directly |
| `source` | Publication and the table or section from which the counts were taken |

## Methods implemented

- **Threshold rule.** A measure on which the AI threshold was matched to the radiologists by design is not compared. Kühl 2024 contributes its specificity-matched operating point to the sensitivity comparison and its sensitivity-matched point to the specificity comparison.
- **Pooled accuracy by reader.** Reitsma bivariate random-effects model on the logit scale, fitted by maximum likelihood and used descriptively. Prediction intervals and I² come from univariate random-effects models.
- **Comparison of AI with radiologists.** Within-study log ratios of sensitivity and of specificity, with variances calculated as if the two readings were independent (a conservative choice), pooled by DerSimonian-Laird random effects. The 95% CI uses the modified Hartung-Knapp-Sidik-Jonkman adjustment, with the scaling factor not allowed below 1. The prediction interval uses the t distribution with k − 2 degrees of freedom. A continuity correction of 0.5 is applied where a cell is zero.
- **Prospective cohort (Dembrower 2023).** Ratios are calculated from the counts and not pooled, because only screen-positive women were verified.
- **Small-study effects.** Deeks' test, regressing the log diagnostic odds ratio on 1/√ESS weighted by the effective sample size (ESS), across the 14 cohorts with complete 2×2 data. This is treated as exploratory.

## Notes on the data

- Several 2×2 tables were reconstructed from reported proportions and denominators. Radiologist counts for reader panels (Kim 2020, Lee 2022, Chen 2023) and summary readers (Frazer 2024, Marinovich 2023) are pseudo-counts derived from the reported sensitivity and specificity. Each case is flagged in the `derivation` column.
- In Koch 2023, negatives were sampled from screen-negative examinations, so radiologist specificity cannot be estimated. The study contributes to the sensitivity comparison only.
- Salim 2020 uses AI-2 (the algorithm with the median area under the curve) in the primary analysis and AI-1 in a sensitivity analysis. Its threshold was matched to first-reader specificity, so it contributes to the sensitivity comparison only.

## Citation

If you use these data or code, please cite the article above. [Add the DOI once published.]

## Licence

[Choose a licence, for example CC BY 4.0 for the data and MIT for the code.]

## Contact

Anindita Das Barshan, Department of Internal Medicine, Ad-din Women's Medical College, Dhaka, Bangladesh. adbarshan@gmail.com

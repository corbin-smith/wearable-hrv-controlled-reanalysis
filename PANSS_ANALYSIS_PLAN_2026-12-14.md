# PANSS analysis plan (fixed 14 December 2026, before the scores were obtained)

Manuscript 2061792, Frontiers in Psychiatry. Requested by Reviewer 2, point 3.

## Status on the day this plan was written

- The individual PANSS scores are in the file `PANSS.csv` of the HRV-ACC record on Zenodo. That file is not in the project folder and has not been opened by either author or by the assistant.
- What is already known, because it is published: the group means (total 71.5, SD 20.2; positive 16.4; negative 19.8; general psychopathology 35.3) and the dataset authors' report that HRV correlated negatively with the general psychopathology score.
- The script `panss_heart_rate.py` was written and tested on made-up random scores on this date. It must not be edited after the real scores are read. If an edit becomes unavoidable (for example, the file has an unexpected layout), the edit and its reason are recorded in the change log.

## Question

Does the association between HRV and general psychopathology that the dataset authors reported hold in the 30-minute window analyzed in this paper, and does it remain with mean heart rate held constant?

## Primary test (one test)

- Sample: the 30 patients. A patient with a missing score is left out of that test and the number is reported.
- Measure: RMSSD over the analysis window (minutes 10 to 40), as used everywhere else in the paper.
- Score: PANSS general psychopathology.
- Statistic: the Spearman correlation, then the partial Spearman correlation with mean heart rate held constant (ranks, then regression; the same statistic as Table 3).
- Test: two-sided, alpha = 0.05, no correction, because it is one test.
- Interval: percentile bootstrap, 2,000 resamples of patients, seed 0, for the unadjusted value, the adjusted value and their difference.

## Reported beside the primary test

- The Spearman correlation of mean heart rate itself with the general psychopathology score. The paper's argument is that heart rate is the baseline an HRV claim has to exceed, so the reader needs this number.

## Secondary and exploratory analyses (labeled as such)

1. RMSSD against the PANSS total, positive and negative scores, unadjusted and with heart rate held constant.
2. Each of the 21 measures of the heart-rate family against the general psychopathology score, unadjusted and with heart rate held constant, with Benjamini-Hochberg correction within each set of 21.
3. Two sensitivity checks of the primary test: age and sex added as covariates; and the one patient whose recording contains a transmission gap left out.

No other PANSS analysis will be run. In particular: no analysis by diagnosis (7 bipolar patients), no item-level analysis, no search over windows or measures.

## Power, stated in advance

With 30 patients, the smallest correlation detectable with 80% power at alpha = 0.05 is about 0.49. The published association may be smaller than that. A result that is not significant will therefore be reported as inconclusive, with its interval, and not as evidence that there is no association.

## How each outcome will be worded

| Outcome | Wording in the paper |
|---|---|
| Unadjusted association significant, adjusted association significant | The association was present and remained with heart rate held constant; the interval is given. |
| Unadjusted significant, adjusted not significant | The association was present and could not be distinguished from zero with heart rate held constant; whether the interval still contains the unadjusted value is stated. |
| Unadjusted not significant | The reported association was not reproduced in this window at this sample size; the interval and the detectable size are given. No claim about heart rate adjustment is made. |

Whatever the outcome, the result goes into the abstract, Section 3.3 and the Discussion, and the full table goes into the Supplementary Material.

## Checks before any association is computed

The script stops unless all of these hold:

1. All 30 patients match between `PANSS.csv` and the results file by identifier.
2. The total equals the sum of the three subscales for every patient.
3. The group means and the SD of the total equal the published values to rounding.

Run `python panss_heart_rate.py --check` first. It performs only these checks.

## What is needed

1. `PANSS.csv`, downloaded from the HRV-ACC record on Zenodo (the version cited in the paper) into the `ECG Pilot` folder, next to `patient_data_summary.csv`.
2. Nothing else. The per-subject results, the heart-rate statistic and the bootstrap settings are already in the project.

## Outputs

- `outputs/comparison/healthy_hrvacc_vs_psych/PANSS_HeartRate.csv`: the primary, baseline, secondary and sensitivity rows.
- `outputs/comparison/healthy_hrvacc_vs_psych/PANSS_HeartRate_Family.csv`: the 21 exploratory measures.
- In the paper: one sentence in the abstract, Section 3.3 (about 150 words), two or three sentences in Section 4.2, and one supplementary table.

---

# Addendum: what happened when the plan was carried out (14 December 2026, evening)

Everything above this line is the plan as written before the scores were obtained. It has not been edited. This addendum records the execution.

## Order of events

1. The plan and the script `panss_heart_rate.py` were written, tested on made-up random scores, and copied to the laptop in `manuscript_v12\REVISION_R1_2026-12-14\` (delivery archive `backup_r7_submitted_2026-12-14\delivery_REVISION_R1_2026-12-14.zip`, written at 17:55 Pacific time; the script there has MD5 `419b52f22588a71b6154e0a1e8d8d31c` with Unix line endings).
2. `PANSS.csv` was downloaded from the HRV-ACC record and placed in the project folder at 20:18 Pacific time.
3. The file was checked, then the analysis was run once.

## The file

- MD5 `dabbf3d9f772c6b0a363bca5b3e29319`, 484 bytes. This is the checksum the Zenodo record of HRV-ACC version 2 (doi:10.5281/zenodo.21886112) lists for `PANSS.csv`.
- 30 patients, all matched to the results file by identifier. No missing score. The total equals the sum of the three subscales for every patient.
- Group means: total 71.47 (SD 20.21), positive 16.37, negative 19.80, general psychopathology 35.30. These equal the published values to rounding.

## One edit to the script, made before any association was computed

The release names its columns `no_of_person`, `PANSS_P`, `PANSS_N`, `PANSS_G` and `PANSS_total`. The script's column recognition looked for "pos", "neg" and "gen" and would have stopped. The recognition was extended to accept names ending in `_P`, `_N` and `_G`. That is the only change: two lines of code and a note in the header. The version as fixed before the scores is in the delivery archive named above, so the difference can be checked.

Disclosure: the scores were visible to the assistant when the file was attached to the conversation, before the script was run. No analysis choice was made or changed after that point.

## Result of the primary test

| | Value | 95% interval | p |
|---|---|---|---|
| RMSSD with PANSS general psychopathology (Spearman ρ, n = 30) | −0.464 | −0.670 to −0.190 | 0.010 |
| The same with mean heart rate held constant | −0.475 | −0.676 to −0.204 | 0.009 |
| Change with adjustment | −0.011 | −0.150 to +0.119 | |
| Mean heart rate with PANSS general psychopathology | +0.064 | −0.263 to +0.395 | 0.739 |

This is the first row of the outcome table in the plan: the association was present and remained with heart rate held constant. The wording fixed for that outcome was used.

## Secondary, sensitivity and exploratory results

- RMSSD with the total score: −0.286 (p = 0.125); with heart rate held constant −0.320 (p = 0.091).
- RMSSD with the positive score: −0.366 (p = 0.047); with heart rate held constant −0.362 (p = 0.054).
- RMSSD with the negative score: −0.021 (p = 0.911); with heart rate held constant −0.072 (p = 0.710).
- Primary test with age and sex added as covariates: −0.471 (p = 0.013).
- Primary test without the recording that contains a transmission gap (n = 29): −0.447 (p = 0.015); with heart rate held constant −0.460 (p = 0.014).
- The 21 measures of the heart-rate family against general psychopathology: 6 had p < 0.05 before correction (RMSSD, LF, HF, VLF and total power, DFA α₂). None was significant after Benjamini-Hochberg correction within the family (smallest adjusted p = 0.052, with or without heart rate held constant).

## Deviations from the plan

None, apart from the column-name edit above. No analysis was added, dropped or rerun with different settings.

## Verification

- An independent recomputation that does not use the project's statistics module reproduced every value above (`logs\audit_tools\audit_r8_additions.py`, 28 checks, 0 failed).
- The supplementary table recomputes each of its cells from the per-subject results and `PANSS.csv` and stops the build if any differs from the script's output.
- These values were computed in the cloud workspace from a copy of the results. `rerun_r8.py` repeats the run on the laptop and compares every number.
- Added 15 December 2026: the run was repeated on the first author's computer (Python 3.14.5; log `logs\rerun_r8_2026-12-15.log`). Every value agreed with the values above; the largest difference in the results files was 0.

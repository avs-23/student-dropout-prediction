# Predicting student dropout

Can a university spot students who are likely to drop out early enough to help them? And how good is that prediction at different points in the year?

This project answers that with scikit-learn on the UCI "students' dropout and academic success" dataset (4,424 students). It is the second version of an earlier attempt of mine. The first one reported a high accuracy, but I found several mistakes in how I had evaluated it (details below), so I rebuilt it from scratch with a cleaner setup.

**Everything is in one notebook:** [`student_dropout_prediction.ipynb`](student_dropout_prediction.ipynb). The saved outputs are included, so you can read the results on GitHub without running anything.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/avs-23/student-dropout-prediction/blob/main/student_dropout_prediction.ipynb)

## What I found

I predict **Dropout** vs **Graduate**. Students still "Enrolled" are left out because their outcome is unknown, which leaves 3,630 students (39.1% dropped out). Numbers are logistic regression, 5-fold CV repeated 3 times.

| When the prediction is made | PR-AUC | Recall at 80% precision |
|---|---|---|
| At enrolment (T0) | 0.819 | 0.601 |
| After semester 1 (T1) | 0.932 | 0.882 |
| After semester 2 (T2) | 0.951 | 0.920 |
| *Always guess "no dropout"* | 0.391 | 0.000 |

*Recall at 80% precision* means: if we only flag a student when we are right at least 80% of the time, what share of real dropouts do we still catch?

A few things stood out:

- **Prediction gets much better once semester 1 results exist.** Before any academic data (T0) the model is only moderately useful. After one semester it catches about 88% of dropouts at 80% precision.
- **A simple model is enough.** Random forest and gradient boosting did not beat logistic regression by a meaningful margin. With the corrected resampled t-test, no difference on PR-AUC was significant (the closest was random forest at T1, p = 0.054, and it was slightly *worse*).
- **The fee columns do a lot of work, and that is a warning sign.** 486 students had fees not up to date and 94% of them dropped out. The dataset doesn't say when those columns were recorded, so they may partly reveal the outcome. At enrolment, removing them drops PR-AUC from 0.819 to 0.714 and recall at 80% precision from 0.601 to 0.304. After semester 1 the drop is smaller (0.932 to 0.912).
- **The model misses scholarship holders more often.** Recall is 0.575 for scholarship holders against 0.911 for everyone else. Dropout is much rarer in that group (13.8% vs 48.4%), but a gap like that is exactly what should be checked before anyone uses a tool like this. Women also get fewer false alarms but a lower recall than men (0.826 vs 0.933), and students aged 20 or under have the lowest recall of the age bands (0.790).
- **Labels matter.** If "Enrolled" students are counted as "not dropout", as in my first version, PR-AUC falls from 0.932 to 0.856 at T1. Those two numbers use different base rates, so they can't be compared directly, but it shows how much this choice changes the picture.

Charts: [`reports/`](reports/)

| | |
|---|---|
| ![metrics by time point](reports/metrics_by_timepoint.png) | ![confusion matrices](reports/confusion.png) |
| ![calibration](reports/calibration.png) | ![permutation importance](reports/permutation_importance.png) |

## What each step of the notebook does

| Section | Task |
|---|---|
| Setup | Set the data and output paths, random seed, number of CV repeats and the operating point (80% precision). |
| 1. Load the data | Read the CSV (handles `;` or `,`), fix a column typo, check for missing values and duplicates. |
| 2. Labels | Turn the 3 outcomes into dropout = 1 / not dropout = 0, leaving out "Enrolled". |
| 3. Feature sets | Build three input sets by time point (T0, T1, T2), drop uninformative columns, set up one-hot encoding for categories and scaling for numbers. |
| 4. Models and metrics | Define four models (majority baseline, logistic regression, random forest, gradient boosting) and the evaluation metrics. |
| 5. Cross-validation | Run repeated stratified 5-fold CV for every model at every time point and summarise as mean ± std. |
| 6. Significance | Compare models against logistic regression with a corrected resampled t-test. |
| 7. Closer look | At T1, pick the threshold for 80% precision, plot confusion matrices and a calibration curve, report the Brier score. |
| 8. Fairness | Compare recall, false-positive rate and flag rate across gender, age, scholarship, debtor and other groups. |
| 9. Importance and label check | Permutation importance on held-out data, and a re-run with "Enrolled" counted as "not dropout". |
| 10. Stress tests | Re-run without the fee columns and without students who had no assessments. |
| 11. Save | Write the models, tables, charts and a small `run_info.json` to `reports/`. |
| 12. Limitations | What this project can and can't say. |

## How this differs from my first version

| First version | This version |
|---|---|
| Scaler and PCA fitted before splitting, so test data leaked into training | Everything inside a `Pipeline`, fitted on training folds only |
| One 80/20 split, best model chosen on the test set | Repeated 5-fold CV, no choosing on test data |
| Accuracy on a 68/32 split | PR-AUC, recall at fixed precision, F1, balanced accuracy, Brier, calibration |
| "Enrolled" counted as "not dropout" | "Enrolled" excluded (old labelling kept as a check) |
| Semester 2 data used without saying when it is known | Three prediction time points |
| Categories scaled as numbers | One-hot encoded |
| Fee columns trusted | Results shown with and without them |
| `exp(feature_importances_)` | Permutation importance |
| No fairness check | Error rates by group |

## Run it yourself

```bash
git clone https://github.com/avs-23/student-dropout-prediction.git
cd student-dropout-prediction
pip install -r requirements.txt
```

The dataset is already included at `data/student_dropout.csv` (see [`data/README.md`](data/README.md)). Then:

```bash
jupyter notebook student_dropout_prediction.ipynb
```

The full run uses 3 CV repeats. For a quicker run, set `N_REPEATS=1` before starting Jupyter. Results are written to `reports/`. The saved models (`*.joblib`) are ignored by git because they depend on the scikit-learn version.

## Project layout

```
.
├── student_dropout_prediction.ipynb   # the whole analysis
├── data/
│   └── README.md                      # where the data comes from and where to put it
├── reports/                           # charts (and tables once you re-run the notebook)
├── requirements.txt
├── LICENSE
└── README.md
```

## Limitations

- The fee columns may reveal the outcome, because I don't know when they were recorded. Read the "without fee columns" numbers as the safer ones.
- My copy of the data has no admission grades, so the enrolment-time model may be weaker than it could be.
- One institution in one country, with no external validation.
- "Enrolled" students are excluded, which changes who the model is being asked about.
- The 80%-precision threshold was picked on the same out-of-fold predictions it is reported on, so it is optimistic. A real deployment would choose it on separate data.
- The fairness table shows differences, not their causes, and some groups are small.
- This is meant to help decide who to offer support to first. It should never be used to deny anyone anything. A flag is a reason to reach out, not a verdict.

## Data and credit

Dataset: Realinho, V., Vieira Martins, M., Machado, J. & Baptista, L. (2021). *Predict students' dropout and academic success.* UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89 (CC BY 4.0).

Code: MIT License, see [`LICENSE`](LICENSE).

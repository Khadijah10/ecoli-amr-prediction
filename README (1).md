# Interpretable Machine Learning for Antimicrobial Resistance (AMR) Prediction in *Escherichia coli*

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)

## Why I Built This
I trained as a veterinarian, and AMR in *E. coli* is something I take seriously. It connects livestock production, companion animal medicine and human healthcare, so a resistance problem on a farm doesn't stay on the farm. In practice, clinicians often have to start treatment before culture-and-sensitivity results come back. If we can anticipate resistance earlier, we can reduce treatment failure and avoid reaching for broad-spectrum antibiotics when we don't need to.

So I built a machine learning pipeline on real *E. coli* surveillance records from the **BV-BRC (PATRIC)** database. It predicts whether an isolate is `Resistant` or `Susceptible` to a given antibiotic, and it uses **SHAP (SHapley Additive exPlanations)** to show me *why* the model predicts what it does. I was especially careful to prevent data leakage, because it's easy to get impressive numbers that mean nothing.

---

## The Data and How I Avoided Leakage
* **Source:** the BV-BRC *E. coli* AMR dataset, with `143,620` raw isolate-antibiotic records and `21` metadata attributes.
* **Keeping only real lab results:** More than 99% of the raw records are marked `Evidence == "Computational Method"`, which means they are themselves model predictions. Training on those would be circular, so I filtered to **`Evidence == "Laboratory Method"`** and to binary `Resistant` vs. `Susceptible` phenotypes. That left roughly 655 wet-lab verified records, with 131 held out for testing.
* **Feature engineering without leakage:**
  * **No raw MICs.** I dropped `Measurement Value` and `Measurement Sign`, because MIC breakpoints directly define the label.
  * **Leave-one-out co-resistance (`other_abx_res_rate`).** For each row, this measures resistance to the *other* antibiotics tested on the same `Genome ID`, with the target row's own outcome subtracted: `(total_res - y) / (total_tested - 1)`. The aim is to capture multidrug co-resistance (for example, resistance travelling together on plasmids) without the target sneaking in.
  * **Drug class and pathotype context.** I mapped each drug to its class (`Beta-Lactam`, `Fluoroquinolone`, `Tetracycline`, `Polymyxin`, etc.) and parsed pathotypes (`UPEC`, `STEC/O157`, `APEC`, `ETEC`) from `Genome Name`.
  * **Splitting by strain.** I used `GroupShuffleSplit` grouped by `Genome ID`, so every antibiotic test from one isolate lands entirely in training or entirely in the test set. The model is always evaluated on genomes it has never seen.

---

## Results (Unseen Holdout Genomes)

| Model | ROC-AUC | PR-AUC | Susceptible Recall | Resistant Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | **0.7879** | **0.6056** | 0.75 | **0.65** | 0.73 |
| **XGBoost Classifier** | 0.7752 | 0.5739 | **0.91** | 0.32 | **0.76** |
| **Random Forest Classifier** | 0.7676 | 0.5624 | 0.84 | 0.44 | 0.73 |

### What I Took From These Numbers
1. **The simpler model won.** Once I restricted the data to lab-verified records, regularized Logistic Regression gave the best discrimination (**ROC-AUC 0.788, PR-AUC 0.606**) and caught the most resistant isolates (**65% recall**). With a dataset this small, the tree ensembles probably didn't have enough data to settle down and beat it. The differences between models are modest, and with only 131 test records I wouldn't read too much into small gaps.
2. **The right model depends on the clinical question.** XGBoost correctly identified **91% of susceptible isolates** (`88/97`), which matters if you want to avoid wrongly ruling out a first-line drug. Logistic Regression is better as a screening tool, where missing resistance is the costlier mistake.

---

## What SHAP Showed Me

![SHAP Feature Importance](shap_feature_importance.png)

* **Meropenem (carbapenem):** Meropenem produced the strongest push toward susceptibility (SHAP ≈ `-1.2`), which fits the fact that carbapenems still work against most *E. coli* isolates in surveillance data.
* **Ampicillin (aminopenicillin):** Ampicillin produced the strongest push toward resistance (SHAP ≈ `+0.8`). This is consistent with how common beta-lactamase-mediated resistance is in clinical and veterinary *E. coli*, although I didn't have gene-level data in this dataset, so I can't confirm the mechanism.
* **Cefuroxime and trimethoprim vs. piperacillin/tazobactam:** The older drugs (`trimethoprim`, `cefuroxime`) pushed predictions toward resistance, while the beta-lactam/beta-lactamase-inhibitor combination (`piperacillin/tazobactam`) pushed toward susceptibility. The model recovered a sensible pharmacological pattern without ever seeing MIC values, which was reassuring. Part of this likely reflects how often each drug is resistant in the data, so I treat it as a sanity check on the model, not a mechanistic finding.

---

## Evaluation Plots

### ROC Curve Comparison
![ROC Curve Comparison](roc_curve_comparison.png)

### Holdout Confusion Matrix (XGBoost)
![XGBoost Confusion Matrix](confusion_matrix_xgb.png)

---

## Repository Structure
```text
├── BVBRC_Ecoli_AMR_Pipeline.py   # Preprocessing, GroupShuffleSplit, training and SHAP, end to end
├── README.md                     # Project documentation, metrics and interpretation
├── roc_curve_comparison.png      # Holdout ROC curves for the 3 classifiers
├── confusion_matrix_xgb.png      # Holdout confusion matrix on unseen Genome IDs
└── shap_feature_importance.png   # SHAP summary plot of the top drug and epidemiological features
```
*(The raw 143,620-row BV-BRC CSV is over GitHub's 100 MB limit, so it isn't in this repo. You can download it directly from [BV-BRC](https://www.bv-brc.org/).)*

---

## How to Run
```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn
python BVBRC_Ecoli_AMR_Pipeline.py
```

---

## Author
**Dere Khadijah Aramide, DVM**
Doctor of Veterinary Medicine (University of Ilorin, 2025) | One-Health AMR and biomedical AI researcher

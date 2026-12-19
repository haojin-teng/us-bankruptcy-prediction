# US Corporate Bankruptcy Prediction

ECON 3916 (Data Science for Economists, Northeastern University) · ML Prediction Project · Haojin Teng

**Dashboard:** https://us-bankruptcy-prediction-ggnc8cmyouau2xdutmrdzf.streamlit.app
**Video (3 min):** https://youtu.be/H_wFtWv2Cos

**Question.** Using a US-listed firm's financial statements for the current and previous fiscal year, can we predict whether it files for Chapter 7 or Chapter 11 bankruptcy in the following year, and is the prediction good enough to change which borrowers a bank reviews?

**Stakeholder.** Credit-risk analysts at commercial banks deciding which corporate borrowers to review more closely. This is a prediction task; no result here is a causal claim.

## Headline result

Reviewing the 10% of firms with the highest random forest scores catches **50% of next-year bankruptcies (95% CI 40–58%)** on a held-out test set of 1,238 firms, compared with 36% for the logistic baseline and 10% for random selection.

| Model | Test ROC-AUC [95% CI] | Test PR-AUC [95% CI] | CV PR-AUC (mean ± SD) |
|---|---|---|---|
| L1 logistic regression (baseline) | 0.817 [0.774, 0.856] | 0.289 [0.214, 0.387] | 0.261 ± 0.021 |
| Random forest | 0.858 [0.815, 0.895] | 0.432 [0.333, 0.534] | 0.395 ± 0.024 |

Intervals: 1,000 bootstrap resamples of the test set. CV: 5-fold stratified cross-validation on the training firms.

## Data

Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2022). Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks. *Future Internet*, 14(8), 244. Source: https://github.com/sowide/bankruptcy_dataset (CC BY 4.0).

`data/financial_{train,validation,test}.csv` are the files from the authors' `dataset_paper.zip`: 6,190 NYSE/NASDAQ firms, one row per firm with 18 accounting variables for its last three fiscal years (1999–2018); 8.1% filed for bankruptcy the following year. The firm-year file `american_bankruptcy_dataset.csv` in the same source was not used: most of its values lost their decimal point, and its label marks every year of a firm that eventually fails.

## Repository

```
data/          source CSVs (the three files are combined, then split 80/20 in the notebooks)
notebooks/     eda.ipynb (distributions, outliers, missing data, three figures)
               milestone3_modeling.ipynb (split, two models, cross-validation, intervals, importance)
outputs/       EDA figures, test metrics and a dashboard screenshot
app.py         Streamlit dashboard (rebuilds the models from data/ on start-up)
requirements.txt
```

## Run

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/eda.ipynb
jupyter nbconvert --to notebook --execute notebooks/milestone3_modeling.ipynb   # or open them in Colab
streamlit run app.py
```

The dashboard lets you choose the share of borrowers to review and see the share of bankruptcies caught (with a 95% bootstrap interval), and score a single firm from its ratios.

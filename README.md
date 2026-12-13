# US Corporate Bankruptcy Prediction

ECON 3916 (Data Science for Economists, Northeastern University) · ML Prediction Project · Haojin Teng

**Video (3 min):** https://youtu.be/H_wFtWv2Cos

**Question.** Using a US-listed firm's financial statements for the current and previous fiscal year, can we predict whether it files for Chapter 7 or Chapter 11 bankruptcy in the following year?

**Stakeholder.** Credit-risk analysts at commercial banks deciding which corporate borrowers to review more closely. This is a prediction task; no result here is a causal claim.

## Data

Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2022). *Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks.* Future Internet, 14(8), 244. Source: https://github.com/sowide/bankruptcy_dataset (CC BY 4.0).

`data/financial_{train,validation,test}.csv` are the files from the authors' `dataset_paper.zip`: 6,190 NYSE/NASDAQ firms, one row per firm with 18 accounting variables for its last three fiscal years (1999–2018); 8.1% filed for bankruptcy the following year. The firm-year file `american_bankruptcy_dataset.csv` in the same source was not used: most of its values lost their decimal point, and its label marks every year of a firm that eventually fails.

## Current results (Milestone 3, held-out test set of 1,238 firms)

| Model | ROC-AUC [95% CI] | PR-AUC [95% CI] |
|---|---|---|
| L1 logistic regression (baseline) | 0.817 [0.774, 0.856] | 0.289 [0.214, 0.387] |
| Random forest | 0.858 [0.815, 0.895] | 0.432 [0.333, 0.534] |

## Repository

```
data/          source CSVs
notebooks/     milestone3_modeling.ipynb (split, models, cross-validation, importance, SCR)
outputs/       test metrics written by the notebook (read by the app)
app.py         Streamlit app
requirements.txt
```

## Run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/milestone3_modeling.ipynb   # or open it in Colab
streamlit run app.py
```

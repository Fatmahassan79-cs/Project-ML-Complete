# Penguin ML Project

Machine Learning course project (Helwan National University – FCI, Fall 2026/2027).
Dataset: Palmer Penguins (`penguins.csv`, 344 rows).

## Files
| File | Purpose |
|------|---------|
| `NB1_clustering.ipynb` | EDA, cleaning (missing values, duplicates, outliers), encoding, scaling, PCA, clustering (K-Means, DBSCAN, Agglomerative) |
| `NB2_classification.ipynb` | Stratified split, SMOTE, 10 classifiers (incl. XGBoost / LightGBM bonus), GridSearchCV, metrics, best-model choice |
| `app.py` | Streamlit GUI (bonus) – predicts species and cluster for new inputs |
| `model_comparison.csv` | Final metrics table of all classifiers |

## How to run
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace NB1_clustering.ipynb
jupyter nbconvert --to notebook --execute --inplace NB2_classification.ipynb
streamlit run app.py
```
Run NB1 first (it creates the cleaned data used by NB2).

## Team contributions
| Member | Contribution |
|--------|--------------|
| | |

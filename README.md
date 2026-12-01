# House Price Prediction

A modular Python machine learning assignment predicting house prices from 12 property features. The initial version uses Linear Regression with a reproducible 80/20 train/test split. Categorical encoding and numeric scaling are fitted on training data only.

## Dataset
The supplied `data/raw/Housing.csv` is the Housing Prices Dataset provided for this assignment. The previously selected source is [Kaggle Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset). Verify the source's redistribution terms before publishing the dataset. Prices are in the dataset's original units; currency is not assumed. `data/inference/new_houses.csv` contains three illustrative input records, not actual observed sales.

## Run on Windows (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
python -m pytest -q
```

## Project structure
- `data/raw/`: original housing data
- `data/inference/`: example houses for prediction
- `data/processed/`: generated cleaned data
- `src/config/`: shared paths and feature names
- `src/`: preprocessing, feature engineering, training, evaluation, prediction and orchestration
- `src/utils/`: logging, metrics and file utilities
- `tests/`: automated pipeline smoke test
- `models/`: generated fitted model
- `outputs/`: generated metrics and predictions

## Outputs
Running `python main.py` produces `models/linear_regression.joblib`, `outputs/metrics.json`, `outputs/predictions.csv` and `data/processed/housing_clean.csv`. The test checks basic pipeline functionality, not real-world accuracy. This is an educational model, not a professional property valuation tool.

## Git assignment roadmap
1. Initialize Git, commit the baseline and push to a new empty GitHub repository.
2. Create a feature branch.
3. Make three separate improvements: stronger data validation, Random Forest regression, and model comparison/visualization.
4. Test each change and commit it separately.
5. Push the feature branch, open a pull request, review, merge, and delete the branch.
6. Pull main locally and clone into a separate folder to verify reproducibility.

The three improvements are intentionally left for the feature-branch exercise. No Git history is pre-created.

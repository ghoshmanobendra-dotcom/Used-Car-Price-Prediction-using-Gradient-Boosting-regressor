# Used Car Price Prediction using Gradient Boosting Regressor

Predicts the listed selling price of used cars in India from their specifications and usage. It is a supervised regression task with `selling_price` as the target.

## Files
| File | Purpose |
|---|---|
| `Used_Car_Price_Prediction.ipynb` | Full workflow with code, outputs and diagrams |
| `cardekho_imputated.csv` | Dataset: 15,411 rows, 14 columns |
| `*.pkl` | Saved model, scaler, encodings and column order (created by the notebook) |

## How to run
1. Install Python 3 and the libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn joblib shap jupyter
   ```
2. Run `jupyter notebook Used_Car_Price_Prediction.ipynb` and choose **Run All**.

In Google Colab, upload both the notebook and the CSV.

## Workflow
Load data → EDA → cleaning and 80/20 split → target encoding (brand, model) → one-hot encoding and scaling → model comparison → Gradient Boosting with tuned parameters → explainability → inference.

## Test set results
| Model | MAE (₹) | RMSE (₹) | R² |
|---|---|---|---|
| Random Forest (default) | 94,881 | 201,261 | 0.946 |
| Gradient Boosting (tuned) | 107,715 | 208,583 | 0.942 |
| Gradient Boosting (default) | 107,316 | 208,921 | 0.942 |
| Decision Tree | 121,095 | 270,502 | 0.903 |
| K-Neighbors | 110,474 | 286,449 | 0.891 |
| Linear / Lasso / Ridge | about 196,763 | about 425,141 | 0.760 |

**Finding:** Random Forest is slightly ahead on this split. Gradient Boosting is very close and shows a smaller gap between training and test R². Its 5-fold cross-validation R² is 0.914.

The most important features for Gradient Boosting are `model_encoded`, `max_power`, `vehicle_age` and `brand_encoded`.

## Sample prediction
```python
predict_car_price(dict(brand='Maruti', model='Swift', vehicle_age=5, km_driven=40000,
    mileage=20.0, engine=1197, max_power=81.8, seats=5, seller_type='Individual',
    fuel_type='Petrol', transmission_type='Manual'))   # about ₹4,78,465
```

## Notes and limitations
- Tuned parameters are taken from the reference notebook. Set `RUN_SEARCH = True` to repeat the 50-candidate search (slow).
- SHAP plots appear after installing `shap` and re-running the SHAP cell.
- Model choice used the test set, and target encoding was done before cross-validation, so scores may be slightly optimistic.
- Listing prices may differ from actual sale prices.
- Results can vary slightly between library versions.

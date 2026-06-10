import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np

df = pd.read_csv("combined_data_latest.csv")

# Features and targets
selected_features = [
    "E_rel", "S_rel", "G_rel", "EPS - Earnings Per Share", "Basic EPS",
    "Income From Continuous Operations", "Operating Income",
    "Total Non-Operating Income/Expense", "Income Taxes",
    "Share Holder Equity", "Total Assets", "Total Liabilities"
]
X = df[selected_features]
targets = {
    "E": df["E_actu"],
    "S": df["S_actu"],
    "G": df["G_actu"]
}

# Models to test
models = {
    "LR": LinearRegression(),
    "RR": Ridge(alpha=1.0),
    "LaR": Lasso(alpha=0.1, max_iter=10000)
}

# Loop over polynomial degrees
for degree in range(1, 5):
    print(f"\nPolynomial Degree {degree}")
    poly = PolynomialFeatures(degree=degree, interaction_only=True)

    # Store RMSEs
    rmse_results = {model_name: {"E": 0, "S": 0, "G": 0} for model_name in models}

    for _ in range(10):  # Repeat 10 runs
        X_tr, X_te, yE_tr, yE_te, yS_tr, yS_te, yG_tr, yG_te = train_test_split(
            X, targets["E"], targets["S"], targets["G"], test_size=0.3, random_state=None
        )

        # Scale --> then polynomial transform
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)

        X_poly_tr = poly.fit_transform(X_tr_scaled)
        X_poly_te = poly.transform(X_te_scaled)

        ys_tr = {"E": yE_tr, "S": yS_tr, "G": yG_tr}
        ys_te = {"E": yE_te, "S": yS_te, "G": yG_te}

        for model_name, model in models.items():
            for label in ["E", "S", "G"]:
                model.fit(X_poly_tr, ys_tr[label])
                y_pred = model.predict(X_poly_te)
                rmse = root_mean_squared_error(ys_te[label], y_pred)
                rmse_results[model_name][label] += rmse

    # Print mean RMSE results
    for model_name in models:
        print(f"\n\t{model_name} Mean RMSEs")
        for label in ["E", "S", "G"]:
            avg_rmse = rmse_results[model_name][label] / 10
            print(f"\t{label} RMSE: {avg_rmse:.4f}")

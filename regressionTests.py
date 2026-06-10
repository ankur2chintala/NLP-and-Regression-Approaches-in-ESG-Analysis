import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LassoLars, RANSACRegressor, HuberRegressor, TheilSenRegressor, BayesianRidge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
# import xgboost
import warnings

df = pd.read_csv("combined_data_latest.csv")

# Features and targets
selected_features = [
    "E_rel", "S_rel", "G_rel", "EPS - Earnings Per Share", "Basic EPS",
    "Income From Continuous Operations", "Operating Income",
    "Total Non-Operating Income/Expense", "Income Taxes",
    "Share Holder Equity", "Total Assets", "Total Liabilities"
]

X_Lars = df.drop(["E_actu", "S_actu", "G_actu", "company", "ticker", "year"], axis='columns')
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
    "LaR": Lasso(alpha=0.1, max_iter=10000),
    "Lars": LassoLars(alpha=1e-2),
    "RANSAC": RANSACRegressor(estimator=LinearRegression(), min_samples=0.8, residual_threshold=1),
    "RF": RandomForestRegressor(),
    "Huber": HuberRegressor(epsilon=1),
    "Theil-Sen": TheilSenRegressor(),
    "GBM": GradientBoostingRegressor(),
    # "XGBoost": xgboost.XGBRegressor(max_depth=3, subsample=0.8)
    "SVR_RBF": SVR(kernel='rbf'),
    "SVR_Linear": SVR(kernel='linear'),
    "Bayesian": BayesianRidge(),
    "Elastic": ElasticNet()
}

# Store RMSEs
rmse_results = {model_name: {"E": 0, "S": 0, "G": 0} for model_name in models}

for _ in range(20):  # Repeat 20 runs
    X_tr, X_te, X_Lars_tr, X_Lars_te, yE_tr, yE_te, yS_tr, yS_te, yG_tr, yG_te = train_test_split(X, X_Lars, targets["E"], targets["S"], targets["G"], test_size=0.2, random_state=None)

    # Scale --> then polynomial transform
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)
    X_Lars_tr_scaled = scaler.fit_transform(X_Lars_tr)
    X_Lars_te_scaled = scaler.transform(X_Lars_te)

    ys_tr = {"E": yE_tr, "S": yS_tr, "G": yG_tr}
    ys_te = {"E": yE_te, "S": yS_te, "G": yG_te}

    for label in ["E", "S", "G"]:
        for model_name, model in models.items():
            if model_name != "Lars":
                model.fit(X_tr_scaled, ys_tr[label])
                y_pred = model.predict(X_te_scaled)
                rmse = root_mean_squared_error(ys_te[label], y_pred)
                warnings.filterwarnings("ignore")
            else:
                model.fit(X_Lars_tr_scaled, ys_tr[label])
                y_pred = model.predict(X_Lars_te_scaled)
                rmse = root_mean_squared_error(ys_te[label], y_pred)
            rmse_results[model_name][label] += rmse

# Print mean RMSE results
for model_name in models:
    print(f"\n\t{model_name} Mean RMSEs")
    for label in ["E", "S", "G"]:
        avg_rmse = rmse_results[model_name][label] / 20
        print(f"\t{label} RMSE: {avg_rmse:.4f}")

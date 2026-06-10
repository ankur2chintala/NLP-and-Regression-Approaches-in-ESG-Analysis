from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import pandas as pd

df = pd.read_csv("combined_data_latest.csv")

# print(df.head())
# print(df.info())
'''
selected_features = ["E_rel", "S_rel", "G_rel", "EPS - Earnings Per Share", "Basic EPS", "Income From Continuous Operations", "Operating Income", "Total Non-Operating Income/Expense", "Income Taxes", "Share Holder Equity", "Total Assets", "Total Liabilities"]

X = df[selected_features]
y1 = df["E_actu"]
y2 = df["S_actu"]
y3 = df["G_actu"]

w1_LR = [0] * len(selected_features)
b1_LR = 0

w2_LR = [0] * len(selected_features)
b2_LR = 0

w3_LR = [0] * len(selected_features)
b3_LR = 0

w1_RR = [0] * len(selected_features)
b1_RR = 0

w2_RR = [0] * len(selected_features)
b2_RR = 0

w3_RR = [0] * len(selected_features)
b3_RR = 0

w1_LaR = [0] * len(selected_features)
b1_LaR = 0

w2_LaR = [0] * len(selected_features)
b2_LaR = 0

w3_LaR = [0] * len(selected_features)
b3_LaR = 0

for j in range(10):
    print(f"\n\nRun {j}:")
    X_r, X_e, y1_tr, y1_te, y2_tr, y2_te, y3_tr, y3_te = train_test_split(X, y1, y2, y3, test_size=0.3)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_r)
    X_te = scaler.transform(X_e)

    #Linear Regression
    model = LinearRegression()
    print("\tLinear Regression")
    
    #For the E_actu target variable
    model.fit(X_tr, y1_tr)
    y1_pred = model.predict(X_te)
    mse = mean_squared_error(y1_te, y1_pred)
    print(f"MSE of E: {mse}")
    w = model.coef_
    b = model.intercept_
    # print("For E:")
    for i in range(12):
        # print(f"Weight({selected_features[i]}) = {w[i]}")
        w1_LR[i] += w[i]
    # print(f"Intercept = {b}\n")
    b1_LR += b

    #For the S_actu target variable
    model.fit(X_tr, y2_tr)
    y2_pred = model.predict(X_te)
    mse = mean_squared_error(y2_te, y2_pred)
    print(f"MSE of S: {mse}")
    w = model.coef_
    b = model.intercept_
    # print("For S:")
    for i in range(12):
        # print(f"Weight({selected_features[i]}) = {w[i]}")
        w2_LR[i] += w[i]
    # print(f"Intercept = {b}\n")
    b2_LR += b

    #For the G_actu target variable
    model.fit(X_tr, y3_tr)
    y3_pred = model.predict(X_te)
    mse = mean_squared_error(y3_te, y3_pred)
    print(f"MSE of G: {mse}")
    w = model.coef_
    b = model.intercept_
    # print("For G:")
    for i in range(12):
        # print(f"Weight({selected_features[i]}) = {w[i]}")
        w3_LR[i] += w[i]
    # print(f"Intercept = {b}")
    b3_LR += b


    #Ridge Linear Regression
    model = Ridge(alpha=1.0)
    print("\n\n\tRidge Regression")
    
    #For the E_actu target variable
    model.fit(X_tr, y1_tr)
    y1_pred = model.predict(X_te)
    mse = mean_squared_error(y1_te, y1_pred)
    print(f"MSE of E: {mse}")
    w = model.coef_
    b = model.intercept_
    # print("For E:")
    for i in range(12):
        # print(f"Weight({selected_features[i]}) = {w[i]}")
        w1_RR[i] += w[i]
    # print(f"Intercept = {b}\n")
    b1_RR += b

    #For the S_actu target variable
    model.fit(X_tr, y2_tr)
    y2_pred = model.predict(X_te)
    mse = mean_squared_error(y2_te, y2_pred)
    print(f"MSE of S: {mse}")
    w = model.coef_
    b = model.intercept_
    # print("For S:")
    for i in range(12):
        # print(f"Weight({selected_features[i]}) = {w[i]}")
        w2_RR[i] += w[i]
    # print(f"Intercept = {b}\n")
    b2_RR += b

    #For the G_actu target variable
    model.fit(X_tr, y3_tr)
    y3_pred = model.predict(X_te)
    mse = mean_squared_error(y3_te, y3_pred)
    print(f"MSE of G: {mse}")
    w = model.coef_
    b = model.intercept_
    # print("For G:")
    for i in range(12):
        # print(f"Weight({selected_features[i]}) = {w[i]}")
        w3_RR[i] += w[i]
    # print(f"Intercept = {b}")
    b3_RR += b


    #Lasso Linear Regression
    model = Lasso(alpha=0.1)
    print("\n\n\tLasso Regression")

    #For the E_actu target variable
    model.fit(X_tr, y1_tr)
    y1_pred = model.predict(X_te)
    mse = mean_squared_error(y1_te, y1_pred)
    print(f"MSE of E: {mse}")
    w = model.coef_
    b = model.intercept_
    # print("For E:")
    for i in range(12):
        # print(f"Weight({selected_features[i]}) = {w[i]}")
        w1_LaR[i] += w[i]
    # print(f"Intercept = {b}\n")
    b1_LaR += b

    #For the S_actu target variable
    model.fit(X_tr, y2_tr)
    y2_pred = model.predict(X_te)
    mse = mean_squared_error(y2_te, y2_pred)
    print(f"MSE of S: {mse}")
    w = model.coef_
    b = model.intercept_
    # print("For S:")
    for i in range(12):
        # print(f"Weight({selected_features[i]}) = {w[i]}")
        w2_LaR[i] += w[i]
    # print(f"Intercept = {b}\n")
    b2_LaR += b

    #For the G_actu target variable
    model.fit(X_tr, y3_tr)
    y3_pred = model.predict(X_te)
    mse = mean_squared_error(y3_te, y3_pred)
    print(f"MSE of G: {mse}")
    w = model.coef_
    b = model.intercept_
    # print("For G:")
    for i in range(12):
        # print(f"Weight({selected_features[i]}) = {w[i]}")
        w3_LaR[i] += w[i]
    # print(f"Intercept = {b}")
    b3_LaR += b

print("\nAveraged out weights over 10 iterations:")
print("\tLinear Regression")
print("For E:")
for i in range(12):
    print(f"Weight({selected_features[i]}) = {w1_LR[i] / j}")
    # w1_RR[i] += w[i]
print(f"Intercept = {b1_LR / j}\n")
print("For S:")
for i in range(12):
    print(f"Weight({selected_features[i]}) = {w2_LR[i] / j}")
    # w1_RR[i] += w[i]
print(f"Intercept = {b2_LR / j}\n")
print("For G:")
for i in range(12):
    print(f"Weight({selected_features[i]}) = {w3_LR[i] / j}")
    # w1_RR[i] += w[i]
print(f"Intercept = {b3_LR / j}\n")

print("\n\n\tRidge Regression")
print("For E:")
for i in range(12):
    print(f"Weight({selected_features[i]}) = {w1_RR[i] / j}")
    # w1_RR[i] += w[i]
print(f"Intercept = {b1_RR / j}\n")
print("For S:")
for i in range(12):
    print(f"Weight({selected_features[i]}) = {w2_RR[i] / j}")
    # w1_RR[i] += w[i]
print(f"Intercept = {b2_RR / j}\n")
print("For G:")
for i in range(12):
    print(f"Weight({selected_features[i]}) = {w3_RR[i] / j}")
    # w1_RR[i] += w[i]
print(f"Intercept = {b3_RR / j}\n")

print("\tLasso Regression")
print("For E:")
for i in range(12):
    print(f"Weight({selected_features[i]}) = {w1_LaR[i] / j}")
    # w1_RR[i] += w[i]
print(f"Intercept = {b1_LaR / j}\n")
print("For S:")
for i in range(12):
    print(f"Weight({selected_features[i]}) = {w2_LaR[i] / j}")
    # w1_RR[i] += w[i]
print(f"Intercept = {b2_LaR / j}\n")
print("For G:")
for i in range(12):
    print(f"Weight({selected_features[i]}) = {w3_LaR[i] / j}")
    # w1_RR[i] += w[i]
print(f"Intercept = {b3_LaR / j}\n")

'''
X = df.drop(["company", "ticker", "E_actu", "S_actu", "G_actu"], axis=1)
y1 = df["E_actu"]
y2 = df["S_actu"]
y3 = df["G_actu"]

features = X.columns

#Lasso Linear Regression
model = LinearRegression()
print("\tLinear Regression")

#For the E_actu target variable
model.fit(X, y1)

w = model.coef_
b = model.intercept_

print("For E:")
for i in range(len(features)):
    if abs(w[i]) > 1.0:    
        print(f"Weight({features[i]}) = {w[i]}")
    else: continue
print(f"Intercept = {b}\n")

# For the S_actu target variable
model.fit(X, y2)

w = model.coef_
b = model.intercept_

print("For S:")
for i in range(len(features)):
    if abs(w[i]) > 1.0:    
        print(f"Weight({features[i]}) = {w[i]}")
    else: continue
print(f"Intercept = {b}\n")

#For the G_actu target variable
model.fit(X, y3)

w = model.coef_
b = model.intercept_

print("For G:")
for i in range(len(features)):
    if abs(w[i]) > 1.0:    
        print(f"Weight({features[i]}) = {w[i]}")
    else: continue
print(f"Intercept = {b}")

# -*- coding: utf-8 -*-
"""AIE_Mod4_Project_1.ipynb

Original file is located at
    https://colab.research.google.com/drive/19wsEwqQeu7Wh5X_A5K0OIrXRJ7ELym-V
"""
# Importing Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

"""Loading the dataset and Assigining Column Names"""

data_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/housing.data"
columns = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS',
    'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
]
housing = pd.read_csv(data_url, delim_whitespace=True, names=columns)

"""Preparing Features and Target"""

X = housing.drop("MEDV", axis=1)  # all features except target
y = housing["MEDV"]               # target

"""Train/Test Split"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

"""Training models: Linear_Regression, Ridge, and Lasso"""

model1 = LinearRegression()
model1.fit(X_train, y_train)

model2 = Ridge()
model2.fit(X_train, y_train)

model3 = Lasso()
model3.fit(X_train, y_train)

"""Predictions for all models"""

y_pred1 = model1.predict(X_test) #Predicting with Linear_Regression
y_pred2 = model2.predict(X_test) #Predicting with Ridge
y_pred3 = model3.predict(X_test) #Predicting with Lasso

"""Determining Evaluation Metrics for Linear Regression"""

mae1 = mean_absolute_error(y_test, y_pred1)
mse1 = mean_squared_error(y_test, y_pred1)
rmse1 = np.sqrt(mse1)
r_sq1 = r2_score(y_test, y_pred1)

print("Linear Regression Model Performance on Test Data:")
print(f"MAE for Linear Regression: {mae1:.3f}")
print(f"MSE for Linear Regression: {mse1:.3f}")
print(f"RMSE for Linear Regression: {rmse1:.3f}")
print(f"R_sqr for Linear Regression: {r_sq1:.3f}")

"""Determining Evaluation Metrics for Ridge"""

mae2 = mean_absolute_error(y_test, y_pred2)
mse2 = mean_squared_error(y_test, y_pred2)
rmse2 = np.sqrt(mse2)
r_sq2 = r2_score(y_test, y_pred2)

print("Ridge Model Performance on Test Data:")
print(f"MAE for Ridge: {mae2:.3f}")
print(f"MSE for Ridge: {mse2:.3f}")
print(f"RMSE for Ridge: {rmse2:.3f}")
print(f"R_sqr for Ridge: {r_sq2:.3f}")

"""Determining Evaluation Metrics for Lasso"""

mae3 = mean_absolute_error(y_test, y_pred3)
mse3 = mean_squared_error(y_test, y_pred3)
rmse3 = np.sqrt(mse3)
r_sq3 = r2_score(y_test, y_pred3)

print("Lasso Model Performance on Test Data:")
print(f"MAE for Lasso: {mae3:.3f}")
print(f"MSE for Lasso: {mse3:.3f}")
print(f"RMSE for Lasso: {rmse3:.3f}")
print(f"R_sqr for Lasso: {r_sq3:.3f}")


###Summary

"""
Based on these metrics, Linear Regression appears to have the best performance overall, with the lowest error metrics (MSE, RMSE, MAE) and almost the same R-squared value as Ridge and Lasso.

Plotting Predicted vs Actual for all the discussed models
"""

plt.scatter(y_test, y_pred1, alpha=0.7, label="Linear Regression")
plt.scatter(y_test, y_pred2, alpha=0.7, label="Ridge")
plt.scatter(y_test, y_pred3, alpha=0.7, label="Lasso")

plt.xlabel("Actual Prices (MEDV)")
plt.ylabel("Predicted Prices")
plt.title("Predicted vs Actual (Multiple Regression)")

# Ideal line for comparison
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color="red", linestyle="--", label="Ideal Line")

plt.legend()
plt.show()
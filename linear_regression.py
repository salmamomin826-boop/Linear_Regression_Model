import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

Small dataset

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])

Create model

model = LinearRegression()

Train model

model.fit(X, y)

Predict values

predictions = model.predict(X)

Calculate error

mse = mean_squared_error(y, predictions)

print("Actual Values:", y)
print("Predicted Values:", predictions)
print("Mean Squared Error:", mse)

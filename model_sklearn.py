# Todo: The same Machine Learning Model in Python using Scikit-learn.

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# House size is X and prices are Y

X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)  # Notice the reshape for sklearn (expects 2D array)
Y = np.array([1.5, 3.0, 4.5, 6.0, 7.5])

model = LinearRegression() # Create and train the model
model.fit(X, Y)

m = model.coef_[0]
b = model.intercept_
print(f"Trained model: Y = {m:.2f}X + {b:.2f}") # Get slope (m) and intercept (b)

Y_pred = model.predict(X) # Predictions for given X

new_size = int(input("Enter the area of the house you wanna see price for (Eg: 6): ")) # Testing the model
predicted_price = model.predict([[new_size]])
print(f"Predicted price for {new_size*1000} sq ft house: {predicted_price[0]:.2f} (£100,000)")

plt.scatter(X, Y, color="blue", label="Actual") # Plot the graph
plt.plot(X, Y_pred, color="red", label="Regression Line") # Plotting the line after training
plt.scatter(new_size, predicted_price, color="green", s=100, marker="o", label="Prediction")
plt.xlabel("House size (1000 sq ft)")
plt.ylabel("House price (£100,000)")
plt.legend()
plt.show()
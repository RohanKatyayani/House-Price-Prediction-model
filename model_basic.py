# Todo: A Basic Machine Learning Model in Python from scratch without any external library use.

import numpy as np
import matplotlib.pyplot as plt

# House size is X and prices are Y

X = np.array([1, 2, 3, 4, 5]) # Size of houses in 1000sq ft
Y = np.array([1.5, 3.0, 4.5, 6.0, 7.5]) # Prices of houses in £100,000/-

# plt.scatter(X, Y, color = "blue")
# plt.xlabel("House Size (1000 sq ft)")
# plt.ylabel("House Prize (£100,000)")
# plt.title("House Prize vs Size")
# plt.show()

def predict(X, m, b):
    return m * X + b # Y = mX + b where m is slope (how steep the line is) and b is the intercept where it crosses the Y-axis

# Now let's define the loss function
# Let's use Mean Squared Error or MSE = average of (predicted - actual)^2

def mse(Y_true, Y_pred):
    return np.mean((Y_true - Y_pred) ** 2)

# Now, we will m & b (Training) by starting with random m, b slowly adjusting them to decrease error and fit line nicely.

m, b = 0.0, 0.0 # Initialise m and b randomly
lr = 0.01 # Learning rate, how big steps we take while learning
epochs = 5000

for epoch in range(epochs): # Training loop that repeats 1000 times
    Y_pred = predict(X, m, b) # Make predictions
    error = Y_pred - Y # Calculate Error

    dm = (2/len(X)) * np.dot(error, X) # Calculate Gradients
    db = (2/len(X)) * np.sum(error)

    m -= lr * dm # Update Parameters
    b -= lr * db

    if epoch % 500 == 0:
        print(f"Epoch {epoch}, MSE: {mse(Y, Y_pred):.4f}, m= {m: .2f}, b= {b: .2f}")

Y_pred = predict(X, m, b) # Prediction after training

new_size = int(input("Enter the area of the house you wanna see price for (Eg: 6): ")) # Testing the model
predicted_price = predict(new_size, m, b)
print(f"Predicted price for a {new_size}000 sq ft House: {predicted_price:.2f} (£100,000)")

plt.scatter(X, Y, color="blue", label="Actual")
plt.plot(X, Y_pred, color="red", label="Predicted Line") # Plotting the line after training
plt.scatter(new_size, predicted_price, color="green", s=100, marker="o", label="Predicted House")
plt.xlabel("House size (1000 sq ft)")
plt.ylabel("House price (£100,000)")
plt.legend()
plt.show()
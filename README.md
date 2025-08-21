# 🏠 House Price Prediction (Linear Regression)

This project demonstrates **linear regression for house price prediction** using two different approaches:
1. A **basic implementation** using pure Python and NumPy (`model_basic.py`)
2. A **scikit-learn implementation** (`model_sklearn.py`)

---

## 📌 Project Overview
We use a simple dataset where:
- **X** = house size (in 1000 sq. ft.)
- **Y** = house price (in £100,000 units)

The models learn a **linear relationship** between house size and price:
Price = m × Size + b
---

## 🚀 Features
- Train and fit a **linear regression model**
- Predict prices for **new house sizes (user input)**
- Visualize results with **matplotlib**:
  - Actual data points
  - Regression line
  - Prediction for user-provided size

---

## 🗂 Files
- `model_basic.py` → Manual implementation using **NumPy** (gradient & prediction)
- `model_sklearn.py` → Implementation using **scikit-learn’s LinearRegression**

---

## 📊 Example Output
- Console shows trained model equation:
- Trained model: Y = 1.50X + 0.00
- Prediction example: Enter the area of the house (in 1000 sq ft): 6
Predicted price for 6000 sq ft house: 9.00 (£100,000)
- Graph output:
- Blue dots → Actual data
- Red line → Regression line
- Green dot → Predicted value
- ![Regression Example](Figure_1.png)

---

## ⚙️ Requirements
Install the required libraries:
```bash
pip install numpy matplotlib scikit-learn
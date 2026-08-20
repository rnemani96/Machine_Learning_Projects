from pathlib import Path

readme = r"""# 🏠 House Price Prediction using Polynomial Regression

A machine learning web application that predicts house prices based on various property characteristics using **Polynomial Regression**.

The application is built using Python, Scikit-learn, Flask, HTML, and CSS. The trained machine learning model is saved using Joblib and the application is ready for deployment on Render.

---

## 🚀 Features

- Predict house prices using machine learning
- Polynomial Regression with Degree 2
- Uses 12 housing features
- Interactive and responsive web interface
- Flask-based backend
- Saved trained ML model using Joblib
- Ready for GitHub and Render deployment

---

## 📊 Dataset

The dataset contains housing information with the following columns:

| Feature | Description |
|---|---|
| `date` | Date associated with the property record |
| `price` | House price (Target) |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `sqft_living` | Living area in square feet |
| `sqft_lot` | Lot area in square feet |
| `floors` | Number of floors |
| `waterfront` | Whether the property has a waterfront |
| `view` | View quality |
| `condition` | Overall condition of the property |
| `sqft_above` | Above-ground living area |
| `sqft_basement` | Basement area |
| `yr_built` | Year the property was built |
| `yr_renovated` | Year the property was renovated |
| `city` | City where the property is located |
| `country` | Country where the property is located |

---

## 🎯 Target Variable

The application predicts:

```text
price

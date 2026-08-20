from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("polynomial_model.pkl")
poly = joblib.load("polynomial_features.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = [[
        float(request.form["bedrooms"]),
        float(request.form["bathrooms"]),
        float(request.form["sqft_living"]),
        float(request.form["sqft_lot"]),
        float(request.form["floors"]),
        float(request.form["waterfront"]),
        float(request.form["view"]),
        float(request.form["condition"]),
        float(request.form["sqft_above"]),
        float(request.form["sqft_basement"]),
        float(request.form["yr_built"]),
        float(request.form["yr_renovated"])
    ]]

    data_poly = poly.transform(data)

    prediction = model.predict(data_poly)[0]

    return render_template(
        "index.html",
        prediction=round(prediction, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)
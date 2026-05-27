from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

with open("linear_regression_model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        budget = float(request.form["Budget"])
        trailer_views = float(request.form["Trailer_views"])
        production_expense = float(request.form["Production_expense"])
        marketing_expense = float(request.form["Marketin_expense"])
        producer_rating = float(request.form["Producer_rating"])

        input_data = np.array([[
            budget,
            trailer_views,
            production_expense,
            marketing_expense,
            producer_rating
        ]])

        prediction = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted Movie Collection: ${prediction:,.2f} Million"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(host = '0.0.0.0',debug=True, port=5001)
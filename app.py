from flask import Flask, render_template, request
import numpy as np
import pickle
import math

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

USD_RATE = 83.0  # INR → USD


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Numeric inputs (INR)
        applicant_income_inr = float(request.form["applicant_income"])
        coapplicant_income_inr = float(request.form["coapplicant_income"])
        loan_amount_inr = float(request.form["loan_amount"])

        # Convert to USD
        applicant_income = applicant_income_inr / USD_RATE
        coapplicant_income = coapplicant_income_inr / USD_RATE
        loan_amount = loan_amount_inr / USD_RATE

        # Feature vector (same order as training)
        input_data = np.array([[
            int(request.form["gender"]),
            int(request.form["married"]),
            int(request.form["dependents"]),
            int(request.form["education"]),
            int(request.form["self_employed"]),
            applicant_income,
            coapplicant_income,
            loan_amount,
            float(request.form["loan_amount_term"]),
            float(request.form["credit_history"]),
            int(request.form["property_area"])
        ]])

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]
        decision_score = model.decision_function(input_scaled)[0]
        probability = sigmoid(decision_score) * 100

        # Risk level
        if probability >= 70:
            risk = "LOW 🟢"
        elif probability >= 40:
            risk = "MEDIUM 🟠"
        else:
            risk = "HIGH 🔴"

        # Explainability
        reasons = []
        if request.form["credit_history"] == "0":
            reasons.append("Poor credit history")
        if loan_amount > (applicant_income + coapplicant_income) * 4:
            reasons.append("High loan-to-income ratio")
        if int(request.form["dependents"]) >= 3:
            reasons.append("High number of dependents")
        if not reasons:
            reasons.append("Strong financial and credit profile")

        result = "Loan Approved ✅" if prediction == 1 else "Loan Not Approved ❌"

        return render_template(
            "index.html",
            prediction_text=result,
            probability=f"{probability:.2f}%",
            risk=risk,
            reasons=reasons
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Invalid input ❌ ({str(e)})"
        )


if __name__ == "__main__":
    app.run(debug=True)

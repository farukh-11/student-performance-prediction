from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("student_performance_model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    # Get values from form
    gender = int(request.form['gender'])
    study_time = float(request.form['studytime'])
    absences = float(request.form['absences'])
    gpa = float(request.form['gpa'])

    # Arrange features in SAME ORDER as training
    features = np.array([[gender, study_time, absences, gpa]])

    prediction = model.predict(features)[0]

    return render_template(
        "index.html",
        prediction_text=f"Predicted Grade Class: {prediction}"
    )

if __name__ == "__main__":
    app.run(debug=True)

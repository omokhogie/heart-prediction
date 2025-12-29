from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler

# Initialize Flask app
app = Flask(__name__)

# Load the dataset
df = pd.read_csv("C:/Users/DELL/Desktop/faith/ski-learn/dhs.csv", encoding='latin-1')

# Prepare features and target
X = df.drop(columns=["patientid", "target", "oldpeak"])
y = df['target']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=43, test_size=0.2)

# Scale the features
scaler = MinMaxScaler(feature_range=(0, 1))
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train the KNN model
knn = KNeighborsClassifier(n_neighbors=8)
knn.fit(X_train, y_train)

# Train the SVM model
svm_model = SVC()
svm_model.fit(X_train, y_train)

@app.route('/')
def home():
    return render_template('mainpage.html')
@app.route('/predict', methods=['POST'])
def predict():
    # Get form data
    user_input = [
        float(request.form['age']),
        float(request.form['gender']),
        float(request.form['cheat pain']),
        float(request.form['restingbp']),
        float(request.form['serumcholestrol']),
        float(request.form['fastingbloodsugar']),
        float(request.form['restingrelectro']),
        float(request.form['maxheartrate']),
        float(request.form['exerciseangia']),
        float(request.form['slope']),
        float(request.form['noofmajorvessels']),
        # float(request.form['oldpeak'])
    ]

    # Scale the input
    user_input_scaled = scaler.transform([user_input])

    # Make predictions with both models
    knn_prediction = knn.predict(user_input_scaled)[0]
    svm_prediction = svm_model.predict(user_input_scaled)[0]

    # Check if both models agree
    if knn_prediction == svm_prediction:
        if knn_prediction == 1:
            result = "Both models predict that the patient has heart disease."
        else:
            result = "Both models predict that the patient does not have heart disease."
    
    else:
        result = f"Models disagree. KNN Prediction: {knn_prediction}, SVM Prediction: {svm_prediction}"

    # Render the same page with the result
    return render_template('mainpage.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
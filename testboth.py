
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Initialize Flask app

# Load the dataset
df = pd.read_csv("ski-learn/dhs.csv", encoding='latin-1')

# Prepare features and target
X = df.drop(columns=["patientid", "target","oldpeak"])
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

# Accept user input for prediction
print("\nEnter values for prediction:")
user_input = []
# test..... Confusion Matrix:
knn_pred = knn.predict(X_test)
svm_pred = svm_model.predict(X_test)

print("=== KNN Model Evaluation ===")
print(classification_report(y_test, knn_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, knn_pred))

print("\n=== SVM Model Evaluation ===")
print(classification_report(y_test, svm_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, svm_pred))
# Find indices where both models agree
agree_indices = np.where(knn_pred == svm_pred)[0]

if len(agree_indices) > 0:
    y_test_agree = y_test.iloc[agree_indices]
    agree_pred = knn_pred[agree_indices]  # or svm_pred[agree_indices], since they are equal

    print("\n=== Evaluation Where Both Models Agree ===")
    print(classification_report(y_test_agree, agree_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test_agree, agree_pred))
else:
    print("\nNo agreement between models on any test sample.")

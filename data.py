import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load data
data = pd.read_csv("student_data _.csv")
data.columns = data.columns.str.strip()

# Drop unnecessary columns
data = data.drop(['StudentID', 'Ethnicity'], axis=1)

# Encode categorical columns
le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = le.fit_transform(data[col])

# 🔥 SELECT ONLY 4 FEATURES FOR TRAINING
X = data[['Gender', 'StudyTimeWeekly', 'Absences', 'GPA']]
y = data['GradeClass']

print("Selected Features:")
print(X.head())

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Save model
joblib.dump(model, "student_performance_model.pkl")
print("Model saved successfully!")
print("Number of features used for training:", X.shape[1])
print("Training columns:", X.columns)


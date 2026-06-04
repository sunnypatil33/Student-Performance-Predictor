import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample Student Data
data = {
    'Attendance': [75, 80, 85, 90, 95, 70, 88, 92, 78, 84],
    'Previous_Marks': [60, 65, 70, 75, 80, 55, 78, 85, 68, 72],
    'Assignment_Score': [70, 75, 80, 85, 90, 65, 82, 88, 74, 79],
    'Study_Hours': [2, 3, 4, 5, 6, 1, 5, 7, 3, 4],
    'Final_Marks': [62, 68, 74, 80, 88, 58, 83, 91, 70, 76]
}

# Create DataFrame
df = pd.DataFrame(data)

# Features
X = df[['Attendance',
        'Previous_Marks',
        'Assignment_Score',
        'Study_Hours']]

# Target
y = df['Final_Marks']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Model Accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# User Input
attendance = float(input("\nEnter Attendance (%): "))
previous_marks = float(input("Enter Previous Exam Marks: "))
assignment_score = float(input("Enter Assignment Score: "))
study_hours = float(input("Enter Study Hours Per Day: "))

# Prediction
prediction = model.predict(
    [[attendance,
      previous_marks,
      assignment_score,
      study_hours]]
)

print("\nPredicted Final Marks:", round(prediction[0], 2))
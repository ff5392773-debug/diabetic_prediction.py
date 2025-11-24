import pandas as pd

# Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
data = pd.read_csv(url, names=columns)

# Explore data
print("First 5 rows:")
print(data.head())

print("\nData Info:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

print("\nOutcome Value Counts:")
print(data['Outcome'].value_counts())

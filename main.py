# Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("iris.csv")

# Display first 5 rows
print("Dataset Preview:\n", df.head())

# Drop unnecessary column
df = df.drop("Id", axis=1)

# Convert species names to numbers
df["Species"] = df["Species"].map({
    "Iris-setosa": 0,
    "Iris-versicolor": 1,
    "Iris-virginica": 2
})

# Split features (X) and target (y)
X = df.drop("Species", axis=1)
y = df["Species"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Print results
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Test with a new sample (FIXED)
sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]],
                      columns=["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"])

prediction = model.predict(sample)

species_map = {
    0: "Iris-setosa",
    1: "Iris-versicolor",
    2: "Iris-virginica"
}

print("\nPredicted Species for sample:", species_map[prediction[0]])
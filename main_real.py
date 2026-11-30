import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

os.makedirs("output", exist_ok=True)

# 1. Load data
df = pd.read_csv("student-mat.csv", sep=";")

# 2. Target: G3 >= 10 -> Pass (1), else Fail (0)
df["result"] = np.where(df["G3"] >= 10, 1, 0)
print(df["result"].value_counts())

# 3. Features
features = ["absences", "studytime", "G1", "G2", "failures",
            "Medu", "Fedu", "famsup", "internet", "address", "higher"]
X = df[features]
y = df["result"]

# 4. Text columns -> numbers
X = pd.get_dummies(X, drop_first=True)
print("Final columns:", X.columns.tolist())

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
}

results = {}
report_text = ""
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, pred)
    results[name] = acc
    rep = classification_report(y_test, pred, target_names=["Fail", "Pass"])
    print(f"\n===== {name} =====")
    print("Accuracy:", round(acc * 100, 2), "%")
    print(rep)
    report_text += f"===== {name} =====\nAccuracy: {acc*100:.2f}%\n{rep}\n"

best_name = max(results, key=results.get)
best_model = models[best_name]
print("\nBest Model:", best_name)

# 7. Save model files first (graph windows close panna thevai illa)
joblib.dump(best_model, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "feature_columns.pkl")

# 8. At-risk students list
df["fail_probability"] = best_model.predict_proba(scaler.transform(X))[:, 0]
at_risk = df[df["fail_probability"] > 0.5].sort_values("fail_probability", ascending=False)
at_risk.to_excel("at_risk_students.xlsx", index=False)
print("At-risk students:", len(at_risk))

# 9. Results text file
with open("output/results.txt", "w") as f:
    f.write("Model Accuracy Results\n======================\n\n")
    f.write(report_text)
    f.write(f"Best Model: {best_name}\n")
    f.write(f"At-risk students: {len(at_risk)}\n")

# 10. Graphs (images save aagum, apram window varum)
cm = confusion_matrix(y_test, best_model.predict(X_test_scaled))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])
plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("output/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
imp.plot(kind="barh", title="Feature Importance")
plt.tight_layout()
plt.savefig("output/feature_importance.png", dpi=150)
plt.show()

plt.bar(results.keys(), results.values())
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.savefig("output/model_comparison.png", dpi=150)
plt.show()
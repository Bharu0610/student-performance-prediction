import streamlit as st
import pandas as pd
import joblib

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("Student Performance Prediction System")
st.write("Enter student details to check if the student is at risk of failing.")

absences = st.slider("Absences (number of classes missed)", 0, 75, 5)
studytime = st.selectbox("Weekly study time", [1, 2, 3, 4],
                         format_func=lambda x: {1: "< 2 hours", 2: "2 to 5 hours",
                                                3: "5 to 10 hours", 4: "> 10 hours"}[x])
G1 = st.slider("First period grade (G1, out of 20)", 0, 20, 10)
G2 = st.slider("Second period grade (G2, out of 20)", 0, 20, 10)
failures = st.selectbox("Past class failures", [0, 1, 2, 3])
Medu = st.selectbox("Mother's education (0 to 4)", [0, 1, 2, 3, 4], index=2)
Fedu = st.selectbox("Father's education (0 to 4)", [0, 1, 2, 3, 4], index=2)
famsup = st.selectbox("Family educational support", ["yes", "no"])
internet = st.selectbox("Internet access at home", ["yes", "no"])
address = st.selectbox("Home area", ["Urban", "Rural"])
higher = st.selectbox("Wants higher education", ["yes", "no"])

if st.button("Predict"):
    row = {
        "absences": absences, "studytime": studytime, "G1": G1, "G2": G2,
        "failures": failures, "Medu": Medu, "Fedu": Fedu,
        "famsup_yes": int(famsup == "yes"),
        "internet_yes": int(internet == "yes"),
        "address_U": int(address == "Urban"),
        "higher_yes": int(higher == "yes"),
    }
    student = pd.DataFrame([row]).reindex(columns=feature_columns, fill_value=0)

    scaled = scaler.transform(student)
    pred = model.predict(scaled)[0]
    prob_fail = model.predict_proba(scaled)[0][0]

    if pred == 0:
        st.error(f"AT RISK: Student may fail (Fail probability: {prob_fail:.1%})")
        st.write("Suggested action: extra classes, mentoring, attendance counselling.")
    else:
        st.success(f"Student is likely to PASS (Fail probability: {prob_fail:.1%})")
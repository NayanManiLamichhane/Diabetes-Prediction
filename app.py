import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn import svm

st.title("Diabetes Prediction")

# 1. Load data and train model
df = pd.read_csv('diabetes.csv')
X = df.drop('Outcome', axis=1)
y = df['Outcome']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = svm.SVC(kernel='linear')
model.fit(X_scaled, y)

# 2. Get user input
st.sidebar.header("Enter Details:")
pregnancies = st.sidebar.slider("Pregnancies", 0, 20, 3)
glucose = st.sidebar.slider("Glucose", 0, 250, 117)
blood_pressure = st.sidebar.slider("Blood Pressure", 0, 150, 72)
skin_thickness = st.sidebar.slider("Skin Thickness", 0, 100, 23)
insulin = st.sidebar.slider("Insulin", 0, 900, 30)
bmi = st.sidebar.slider("BMI", 0.0, 70.0, 32.0)
dpf = st.sidebar.slider("Diabetes Pedigree Function", 0.0, 3.0, 0.37)
age = st.sidebar.slider("Age", 21, 100, 29)

# 3. Predict
if st.button("Predict"):
    input_data = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]], 
                              columns=X.columns)
    prediction = model.predict(scaler.transform(input_data))
    
    if prediction[0] == 1:
        st.error("Result: Diabetic")
    else:
        st.success("Result: Not Diabetic")

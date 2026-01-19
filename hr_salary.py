import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import streamlit as st

# ----------------------
# Load Dataset
# ----------------------
data = pd.read_csv('salary_data.csv')

# Encode categorical columns
le_dict = {}
categorical_cols = ['Education', 'Location', 'Job_Role']
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    le_dict[col] = le  # Save encoders

# Features and Target
X = data.drop('Salary', axis=1)
y = data['Salary']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate Model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# ----------------------
# Streamlit Dashboard
# ----------------------
st.set_page_config(page_title="HR Salary Dashboard", layout="wide")

st.title("💼 HR Salary Dashboard")
st.write("fill up and predict the average salary for the employee")

# Show metrics


st.divider()

# Input section
st.subheader("🧑‍💻 Predict Salary for a New Employee")

experience = st.number_input("Experience (years)", min_value=0, max_value=50, value=2)

education = st.selectbox("Education", le_dict['Education'].classes_)
location = st.selectbox("Location", le_dict['Location'].classes_)
job_role = st.selectbox("Job Role", le_dict['Job_Role'].classes_)

# Encode input run 
input_data = pd.DataFrame({
    'Experience': [experience],
    'Education': [le_dict['Education'].transform([education])[0]],
    'Location': [le_dict['Location'].transform([location])[0]],
    'Job_Role': [le_dict['Job_Role'].transform([job_role])[0]]
})

# Scale input
input_scaled = scaler.transform(input_data)

# Predict
if st.button("Predict Salary"):
    predicted_salary = model.predict(input_scaled)[0]
    st.success(f"💰 Predicted Salary: ₹{predicted_salary:,.0f}")
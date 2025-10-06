# create_scalers.py
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

# adjust path if your CSV is elsewhere
df = pd.read_csv("Titanic-Dataset.csv")

# same cleaning as your training
df["Age"] = df["Age"].fillna(df["Age"].mean())
df = df.dropna()
df = df.drop(columns=["Name", "Embarked", "Cabin", "Ticket"])

# label encode sex the same way
le = LabelEncoder()
df["Sex"] = le.fit_transform(df["Sex"])

# scaler for PassengerId (fit on the training values)
scaler_pid = StandardScaler()
scaler_pid.fit(df[["PassengerId"]])

# scaler for Fare (fit on the training values)
scaler_fare = StandardScaler()
scaler_fare.fit(df[["Fare"]])

# save them
joblib.dump(scaler_pid, "scaler_passengerid.pkl")
joblib.dump(scaler_fare, "scaler_fare.pkl")
joblib.dump(le, "labelencoder_sex.pkl")

print("Saved scaler_passengerid.pkl, scaler_fare.pkl and labelencoder_sex.pkl")

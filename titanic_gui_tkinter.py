# titanic_gui_tkinter.py
import os
import joblib
import numpy as np
import tkinter as tk
from tkinter import messagebox

# --- Load artifacts ---
MODEL_FILE = "titanic_logreg_model.pkl"
FEAT_FILE = "titanic_feature_names.pkl"
SCALER_PID = "scaler_passengerid.pkl"
SCALER_FARE = "scaler_fare.pkl"
LE_SEX = "labelencoder_sex.pkl"

if not os.path.exists(MODEL_FILE) or not os.path.exists(FEAT_FILE):
    raise FileNotFoundError("Make sure titanic_logreg_model.pkl and titanic_feature_names.pkl are in the same folder as this script.")

model = joblib.load(MODEL_FILE)
feature_names = joblib.load(FEAT_FILE)

scaler_pid = joblib.load(SCALER_PID) if os.path.exists(SCALER_PID) else None
scaler_fare = joblib.load(SCALER_FARE) if os.path.exists(SCALER_FARE) else None
le_sex = joblib.load(LE_SEX) if os.path.exists(LE_SEX) else None

# --- Simple UI ---
root = tk.Tk()
root.title("Titanic Survival Predictor")

# We'll show fields for the usual features (if present in feature list)
entries = {}

def add_row(label_text, row):
    tk.Label(root, text=label_text).grid(row=row, column=0, sticky="w", padx=4, pady=2)
    e = tk.Entry(root)
    e.grid(row=row, column=1, padx=4, pady=2)
    return e

row = 0
if "PassengerId" in feature_names:
    entries["PassengerId"] = add_row("PassengerId (int) [optional]:", row); row+=1

if "Pclass" in feature_names:
    entries["Pclass"] = add_row("Pclass (1,2,3):", row); row+=1

if "Sex" in feature_names:
    entries["Sex"] = add_row("Sex (male/female):", row); row+=1

if "Age" in feature_names:
    entries["Age"] = add_row("Age (years):", row); row+=1

if "SibSp" in feature_names:
    entries["SibSp"] = add_row("Siblings/Spouses aboard (SibSp):", row); row+=1

if "Parch" in feature_names:
    entries["Parch"] = add_row("Parents/Children aboard (Parch):", row); row+=1

if "Fare" in feature_names:
    entries["Fare"] = add_row("Fare (float):", row); row+=1

def predict():
    try:
        # collect raw inputs; default to zeros if missing
        raw = {}
        for name, widget in entries.items():
            val = widget.get().strip()
            if val == "":
                # some reasonable defaults
                if name == "PassengerId":
                    raw[name] = 0
                elif name in ("Sex",):
                    raw[name] = "male"
                else:
                    raw[name] = 0
            else:
                raw[name] = val

        # encode Sex
        if "Sex" in raw:
            s = raw["Sex"]
            if le_sex is not None:
                sex_enc = int(le_sex.transform([s.lower() if isinstance(s, str) else s])[0])
            else:
                sex_enc = 1 if str(s).lower().startswith("m") else 0
            raw["Sex"] = sex_enc

        # numeric casts
        for k in ("PassengerId", "Pclass", "SibSp", "Parch"):
            if k in raw:
                raw[k] = int(float(raw[k]))

        for k in ("Age", "Fare"):
            if k in raw:
                raw[k] = float(raw[k])

        # apply scalers exactly to the two fields if scalers exist
        if scaler_pid is not None and "PassengerId" in raw:
            raw["PassengerId"] = float(scaler_pid.transform([[raw["PassengerId"]]])[0][0])
        if scaler_fare is not None and "Fare" in raw:
            raw["Fare"] = float(scaler_fare.transform([[raw["Fare"]]])[0][0])

        # assemble input row following feature_names order
        x = []
        for fname in feature_names:
            if fname not in raw:
                # if model expects a feature not provided, set to 0
                x.append(0.0)
            else:
                x.append(float(raw[fname]))

        X = np.array([x])  # shape (1, n_features)
        pred = int(model.predict(X)[0])
        prob = model.predict_proba(X)[0].max() if hasattr(model, "predict_proba") else None
        if pred == 1:
            message = f"Prediction: SURVIVED ✅\nConfidence (if available): {prob:.2f}" if prob is not None else "Prediction: SURVIVED ✅"
            messagebox.showinfo("Result", message)
        else:
            message = f"Prediction: DID NOT SURVIVE ❌\nConfidence (if available): {prob:.2f}" if prob is not None else "Prediction: DID NOT SURVIVE ❌"
            messagebox.showinfo("Result", message)
    except Exception as e:
        messagebox.showerror("Error", str(e))

tk.Button(root, text="Predict", command=predict).grid(row=row, column=0, columnspan=2, pady=8)

root.mainloop()

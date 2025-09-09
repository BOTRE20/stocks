import gradio as gr
import pandas as pd
import numpy as np
import joblib  # si tu sauvegardes tes objets avec joblib

# --- Charge tes objets sauvegardés ou définis-les ici ---

# Exemple si tu as sauvegardé le scaler et le modèle :
# scaler = joblib.load("scaler.pkl")
# best_model = joblib.load("best_model.pkl")

# Sinon, tu peux les définir dans ce fichier si tu es en même session.

# Exemple: features.columns.tolist() sauvegardée dans une variable
feature_columns = ['store', 'item', 'month', 'day', 'weekend', 'm1', 'm2', 'weekday']  # adapte selon ton cas

def predict_sales(store, item, month, day, weekend, m1, m2, weekday):
    X_new = pd.DataFrame([{
        'store': store,
        'item': item,
        'month': month,
        'day': day,
        'weekend': weekend,
        'm1': m1,
        'm2': m2,
        'weekday': weekday
    }])
    
    # Nettoyage des colonnes
    cols_to_drop = [col for col in X_new.columns if col not in feature_columns]
    if cols_to_drop:
        X_new = X_new.drop(columns=cols_to_drop)
    missing_cols = [col for col in feature_columns if col not in X_new.columns]
    for col in missing_cols:
        X_new[col] = 0
    X_new = X_new[feature_columns]
    
    # Normalisation et prédiction
    X_new_scaled = scaler.transform(X_new)
    pred = best_model.predict(X_new_scaled)[0]
    return f"Prévision des ventes : {pred:.2f}"

iface = gr.Interface(
    fn=predict_sales,
    inputs=[
        gr.Number(label="store", value=1, precision=0),
        gr.Number(label="item", value=1, precision=0),
        gr.Number(label="month", value=1, precision=0),
        gr.Number(label="day", value=1, precision=0),
        gr.Number(label="weekend", value=0, precision=0),
        gr.Number(label="m1", value=0),
        gr.Number(label="m2", value=0),
        gr.Number(label="weekday", value=0, precision=0),
    ],
    outputs="text",
    title="Prédiction des ventes"
)

iface.launch()

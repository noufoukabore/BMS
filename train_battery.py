import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import glob

# --- CONFIGURATION DES COLONNES (D'après ton image) ---
COL_CYCLE = 'Cycle_Index'
COL_CAPACITY = 'Discharge_Capacity'
COL_VOLTAGE = 'Voltage'

def load_data():
    fichiers = glob.glob("*.csv")
    if not fichiers:
        print("Erreur : Aucun fichier CSV trouvé dans le dossier.")
        return None
    
    file_path = fichiers[0]
    print(f"Chargement de : {file_path}")
    
    # On charge uniquement les colonnes nécessaires pour gagner de la mémoire (tu as 24Go mais c'est une bonne habitude)
    df = pd.read_csv(file_path, usecols=[COL_CYCLE, COL_CAPACITY])
    
    # On calcule la capacité max par cycle (Etat de santé)
    print("Calcul de la dégradation par cycle...")
    data = df.groupby(COL_CYCLE)[COL_CAPACITY].max().values
    
    # Nettoyage : enlever les valeurs à 0 ou aberrantes au début
    data = data[data > 0.1] 
    
    return data.reshape(-1, 1)

def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)

# --- EXECUTION ---
WINDOW_SIZE = 10 
raw_data = load_data()

if raw_data is not None:
    # Normalisation
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(raw_data)

    # Création des séquences pour le LSTM
    X, y = create_sequences(scaled_data, WINDOW_SIZE)

    # Séparation 80% Entraînement / 20% Test
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Architecture du modèle LSTM
    model = Sequential([
        LSTM(64, activation='relu', input_shape=(WINDOW_SIZE, 1), return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')

    print(f"Entraînement sur {len(X_train)} échantillons...")
    history = model.fit(X_train, y_train, epochs=50, batch_size=16, 
                        validation_data=(X_test, y_test), verbose=1)

    # Sauvegarde du modèle pour l'étape Vitis AI
    model.save('model_RUL.h5')
    print("Modèle sauvegardé : model_RUL.h5")

    # Visualisation
    predictions = model.predict(X_test)
    plt.figure(figsize=(10,6))
    plt.plot(scaler.inverse_transform(y_test), label='Capacité Réelle', color='blue')
    plt.plot(scaler.inverse_transform(predictions), label='Prédiction IA', color='red', linestyle='--')
    plt.xlabel('Cycles')
    plt.ylabel('Capacité (Ah)')
    plt.legend()
    plt.title("Prédiction de la fin de vie (RUL)")
    plt.show()
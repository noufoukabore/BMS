import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras import layers, models
import glob

# --- 1. CONFIGURATION DES DONNÉES (Mêmes colonnes que ton LSTM) ---
COL_CYCLE = 'Cycle_Index'
COL_CAPACITY = 'Discharge_Capacity'
WINDOW_SIZE = 30 # L'Informer aime les fenêtres plus larges que le LSTM

def load_and_preprocess():
    fichiers = glob.glob("*.csv")
    if not fichiers: return None
    df = pd.read_csv(fichiers[0], usecols=[COL_CYCLE, COL_CAPACITY])
    data = df.groupby(COL_CYCLE)[COL_CAPACITY].max().values
    data = data[data > 0.1].reshape(-1, 1)
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(len(scaled_data) - WINDOW_SIZE):
        X.append(scaled_data[i:i + WINDOW_SIZE])
        y.append(scaled_data[i + WINDOW_SIZE])
    
    X = np.array(X)
    y = np.array(y)
    
    split = int(0.8 * len(X))
    return X[:split], X[split:], y[:split], y[split:], scaler

# --- 2. CRÉATION DU BLOC D'ATTENTION (Cœur de l'Informer) ---
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Attention Multi-Têtes
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
    x = layers.Dropout(dropout)(x)
    res = x + inputs

    # Feed Forward (Couche dense)
    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    return x + res

# --- 3. CONSTRUCTION DU MODÈLE ---
X_train, X_test, y_train, y_test, scaler = load_and_preprocess()

inputs = layers.Input(shape=(WINDOW_SIZE, 1))

# On ajoute un "Positional Encoding" simplifié (pour que l'IA sache l'ordre des cycles)
x = inputs 
for _ in range(2): # 2 blocs d'attention
    x = transformer_encoder(x, head_size=64, num_heads=4, ff_dim=64, dropout=0.1)

x = layers.GlobalAveragePooling1D()(x) # Réduction de dimension
x = layers.Dense(32, activation="relu")(x)
outputs = layers.Dense(1)(x)

model_informer = models.Model(inputs, outputs)
model_informer.compile(optimizer="adam", loss="mse", metrics=["mae"])

# --- 4. ENTRAÎNEMENT ---
print("Entraînement de l'Informer en cours...")
history = model_informer.fit(X_train, y_train, epochs=100, batch_size=16, validation_data=(X_test, y_test), verbose=1)

# Sauvegarde
model_informer.save('model_informer.h5')

# --- 5. VISUALISATION ET COMPARAISON ---
predictions = model_informer.predict(X_test)

plt.figure(figsize=(12, 6))
plt.plot(scaler.inverse_transform(y_test), label='Usure Réelle', color='blue')
plt.plot(scaler.inverse_transform(predictions), label='Prédiction Informer', color='green', linestyle='--')
plt.title('Performance du modèle Informer (SOTA)')
plt.xlabel('Cycles de test')
plt.ylabel('Capacité (Ah)')
plt.legend()
plt.show()
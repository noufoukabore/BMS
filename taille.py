import os
import tensorflow as tf

# Charger le modèle
model = tf.keras.models.load_model('model_informer.h5')

# 1. Calcul de la taille du fichier
size_kb = os.path.getsize('model_informer.h5') / 1024
size_mb = size_kb / 1024

# 2. Comptage des paramètres
total_params = model.count_params()

print("-" * 30)
print(f"ANALYSE DU MODÈLE INFORMER")
print("-" * 30)
print(f"Taille du fichier : {size_kb:.2f} KB ({size_mb:.2f} MB)")
print(f"Nombre total de paramètres : {total_params:,}")
print("-" * 30)

# Vérifier si c'est compatible avec l'embarqué (Estimation)
if size_kb < 1024:
    print("Statut : TRÈS LÉGER (Idéal pour microcontrôleur)")
elif size_kb < 10240:
    print("Statut : MOYEN (OK pour FPGA type Zynq-7000)")
else:
    print("Statut : LOURD (Nécessite une optimisation/quantification)")
import tensorflow as tf
import numpy as np
import os
from tensorflow.keras import layers, models

# Reconstruire Transformer
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0.1):
    x   = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x   = layers.MultiHeadAttention(
              key_dim=head_size, num_heads=num_heads,
              dropout=dropout)(x, x)
    res = x + inputs
    x   = layers.LayerNormalization(epsilon=1e-6)(res)
    x   = layers.Conv1D(filters=ff_dim, kernel_size=1, activation='relu')(x)
    x   = layers.Dropout(dropout)(x)
    x   = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    return x + res

inp = layers.Input(shape=(30, 1))
x   = inp
for _ in range(2):
    x = transformer_encoder(x, head_size=64, num_heads=4, ff_dim=64)
x       = layers.GlobalAveragePooling1D()(x)
x       = layers.Dense(32, activation='relu')(x)
outputs = layers.Dense(1)(x)
model_tr = models.Model(inp, outputs)
model_tr.compile(optimizer='adam', loss='mse')

params      = model_tr.count_params()
taille_fp32 = params * 4 / 1e6
sz_h5       = os.path.getsize('model_informer.h5') / 1e6

print(f'Parametres Transformer : {params:,}')
print(f'Taille FP32 theorique  : {taille_fp32:.4f} MB')
print(f'Taille INT8 theorique  : {taille_fp32/4:.4f} MB')
print(f'Taille fichier H5      : {sz_h5:.4f} MB')

# Conversion TFLite optimisee
tf.saved_model.save(model_tr, 'model_transformer_saved2')
converter = tf.lite.TFLiteConverter.from_saved_model(
                'model_transformer_saved2')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite = converter.convert()

with open('model_transformer.tflite', 'wb') as f:
    f.write(tflite)

sz_tflite = len(tflite) / 1e6
print(f'TFLite optimise        : {sz_tflite:.4f} MB')
print(f'Reduction vs H5        : {sz_h5/sz_tflite:.1f}x')
print()
print('=== RAPPORT FINAL PHASE 2 ===')
print(f'LSTM      : 0.3893 MB -> 0.0235 MB (16.6x)')
print(f'Transf.   : {sz_h5:.4f} MB -> {sz_tflite:.4f} MB ({sz_h5/sz_tflite:.1f}x)')
print('Phase 2 terminee !')
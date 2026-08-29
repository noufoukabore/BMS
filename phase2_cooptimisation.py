import tensorflow as tf
import numpy as np
import os

print("=" * 50)
print("PHASE 2 - CO-OPTIMISATION INT8")
print("=" * 50)

def quantifier(saved_dir, nom_tflite, window_size):
    print(f"\nTraitement : {saved_dir}")

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def calib_data():
        for _ in range(100):
            yield [np.random.randn(1, window_size, 1).astype(np.float32)]

    converter.representative_dataset = calib_data
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type  = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()

    with open(nom_tflite, 'wb') as f:
        f.write(tflite_model)

    # Taille dossier SavedModel
    taille_saved = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, dn, fn in os.walk(saved_dir)
        for f in fn
    )
    taille_tflite = len(tflite_model)
    reduction = taille_saved / taille_tflite

    print(f"  Taille FP32 : {taille_saved/1e6:.3f} MB")
    print(f"  Taille INT8 : {taille_tflite/1e6:.3f} MB")
    print(f"  Reduction   : {reduction:.1f}x")
    return taille_saved, taille_tflite

t1_h5, t1_tflite = quantifier('saved_lstm',
                                'model_lstm_int8.tflite', 10)
t2_h5, t2_tflite = quantifier('saved_informer',
                                'model_informer_int8.tflite', 30)

print("\n" + "=" * 50)
print("RAPPORT FINAL")
print("=" * 50)
print(f"LSTM     : {t1_h5/1e6:.3f} MB -> {t1_tflite/1e6:.3f} MB")
print(f"Informer : {t2_h5/1e6:.3f} MB -> {t2_tflite/1e6:.3f} MB")
print("Phase 2 terminee !")

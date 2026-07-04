import os
import sys
import types
import tensorflow as tf

# Mock tensorflow_hub to bypass the estimator issue in TF 2.16+
mock_hub = types.ModuleType('tensorflow_hub')
mock_hub.KerasLayer = tf.keras.layers.Layer
sys.modules['tensorflow_hub'] = mock_hub
sys.modules['tensorflow_hub.estimator'] = types.ModuleType('tensorflow_hub.estimator')

import tensorflowjs as tfjs



MODEL_DIR = "model_output"
model_path = os.path.join(MODEL_DIR, "pokemon_audio_model.h5")

print("Loading Keras model...")
model = tf.keras.models.load_model(model_path)

print("Converting to TFJS...")
tfjs_path = os.path.join(MODEL_DIR, "tfjs_model")
tfjs.converters.save_keras_model(model, tfjs_path)
print(f"Saved TFJS model to {tfjs_path}")

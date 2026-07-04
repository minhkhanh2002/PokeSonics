import os
import sys
import types
import tensorflow as tf

mock_estimator = types.ModuleType('estimator')
mock_estimator.Exporter = type('Exporter', (), {})
tf.compat.v1.estimator = mock_estimator

mock_hub = types.ModuleType('tensorflow_hub')
mock_hub.estimator = types.ModuleType('tensorflow_hub.estimator')
mock_hub.estimator.LatestModuleExporter = type('LatestModuleExporter', (tf.compat.v1.estimator.Exporter,), {})
sys.modules['tensorflow_hub'] = mock_hub
sys.modules['tensorflow_hub.estimator'] = mock_hub.estimator

import tensorflowjs as tfjs


MODEL_DIR = "model_output"
model_path = os.path.join(MODEL_DIR, "pokemon_audio_model.h5")

input_shape = (80000, 1)
model = tf.keras.models.Sequential([
    tf.keras.layers.InputLayer(input_shape=input_shape),
    tf.keras.layers.Conv1D(16, kernel_size=64, strides=4, activation='relu'),
    tf.keras.layers.MaxPooling1D(pool_size=4),
    tf.keras.layers.Conv1D(32, kernel_size=32, strides=2, activation='relu'),
    tf.keras.layers.MaxPooling1D(pool_size=4),
    tf.keras.layers.Conv1D(64, kernel_size=16, strides=2, activation='relu'),
    tf.keras.layers.MaxPooling1D(pool_size=2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(73, activation='softmax')
])

print("Loading weights...")
model.load_weights(model_path)

print("Converting to TFJS...")
tfjs_path = os.path.join(MODEL_DIR, "tfjs_model")
tfjs.converters.save_keras_model(model, tfjs_path)
print(f"Saved TFJS model to {tfjs_path}")

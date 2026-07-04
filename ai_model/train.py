import os
import glob
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import json

DATA_DIR = r"..\data\sound"
MODEL_DIR = r"model_output"
os.makedirs(MODEL_DIR, exist_ok=True)

# Parameters
SR = 8000 # Downsample to 8kHz for smaller input
DURATION = 10.0 # Maximum duration in seconds
SAMPLES = int(SR * DURATION)
AUGMENTATION_COUNT = 30

def load_audio(file_path):
    y, sr = librosa.load(file_path, sr=SR)
    return y

def create_sample(y, is_random=True):
    if len(y) > SAMPLES:
        # If longer than 10s, take a random 10s crop
        if is_random:
            start = np.random.randint(0, len(y) - SAMPLES)
            return y[start:start+SAMPLES]
        return y[:SAMPLES]
    
    padding = SAMPLES - len(y)
    if is_random:
        pad_start = np.random.randint(0, padding + 1)
    else:
        pad_start = 0
    pad_end = padding - pad_start
    return np.pad(y, (pad_start, pad_end), 'constant')

def add_noise(data, noise_factor=0.005):
    # Simulate background noise (could be music or people talking)
    noise = np.random.randn(len(data))
    augmented_data = data + noise_factor * noise
    return augmented_data.astype(type(data[0]))

print("Loading and augmenting data...")
X = []
y_labels = []
class_names = []

audio_files = glob.glob(os.path.join(DATA_DIR, "*.MP3"))
audio_files.sort()

for file_path in audio_files:
    filename = os.path.basename(file_path)
    label = os.path.splitext(filename)[0]
    class_names.append(label)
    
    print(f"Processing {label}...")
    original_audio = load_audio(file_path)
    
    X.append(create_sample(original_audio, is_random=False))
    y_labels.append(label)
    
    # Data Augmentation
    for _ in range(AUGMENTATION_COUNT):
        aug_audio = create_sample(original_audio, is_random=True)
        
        if np.random.rand() > 0.1: # More likely to have noise
            # Higher noise factor to simulate background music/arcade sounds
            aug_audio = add_noise(aug_audio, noise_factor=np.random.uniform(0.005, 0.05))
            
        X.append(aug_audio)
        y_labels.append(label)

X = np.array(X)
print("Data shape:", X.shape)

le = LabelEncoder()
y_encoded = le.fit_transform(y_labels)
num_classes = len(le.classes_)

label_mapping = {str(i): name for i, name in enumerate(le.classes_)}
with open(os.path.join(MODEL_DIR, "labels.json"), "w") as f:
    json.dump(label_mapping, f, indent=4)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print("Building model...")
input_shape = (X_train.shape[1], 1)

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
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Training model...")
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test))

loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc*100:.2f}%")

model_path = os.path.join(MODEL_DIR, "pokemon_audio_model.h5")
model.save(model_path)
print(f"Saved Keras model to {model_path}")

print("Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

tflite_path = os.path.join(MODEL_DIR, "model.tflite")
with open(tflite_path, "wb") as f:
    f.write(tflite_model)
print(f"Saved TFLite model to {tflite_path}")

print("Converting to TFJS...")
import tensorflowjs as tfjs
tfjs_path = os.path.join(MODEL_DIR, "tfjs_model")
tfjs.converters.save_keras_model(model, tfjs_path)
print(f"Saved TFJS model to {tfjs_path}")

print("Training and export complete!")

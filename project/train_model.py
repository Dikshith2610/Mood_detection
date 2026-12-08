
import os
import pickle
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# -----------------------------
# 1. Configuration
# -----------------------------

DATASET_PATH = "dataset.xlsx"
MODEL_DIR = "models"

MAX_WORDS = 10000
MAX_LENGTH = 100
EMBEDDING_DIM = 64
BATCH_SIZE = 16
EPOCHS = 20

MOODS = ["Happy", "Sad", "Angry", "Fear", "Neutral"]

os.makedirs(MODEL_DIR, exist_ok=True)

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)


# -----------------------------
# 2. Load Excel dataset
# -----------------------------

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        "dataset.xlsx was not found in the project folder."
    )

data = pd.read_excel(DATASET_PATH)

required_columns = {"text", "mood"}

if not required_columns.issubset(data.columns):
    raise ValueError(
        "Excel file must contain columns named 'text' and 'mood'."
    )

data = data[["text", "mood"]].dropna()

data["text"] = data["text"].astype(str).str.strip()
data["mood"] = data["mood"].astype(str).str.strip().str.title()

data = data[
    (data["text"] != "") &
    (data["mood"].isin(MOODS))
]

data = data.drop_duplicates(subset=["text", "mood"])

if data.empty:
    raise ValueError("No valid labelled messages found.")

print("\nDataset loaded successfully!")
print("Total messages:", len(data))
print("\nMood distribution:")
print(data["mood"].value_counts())


# -----------------------------
# 3. Validate mood categories
# -----------------------------

found_moods = set(data["mood"])
missing_moods = set(MOODS) - found_moods

if missing_moods:
    raise ValueError(
        f"Missing mood categories: {missing_moods}"
    )

class_counts = data["mood"].value_counts()

if class_counts.min() < 2:
    raise ValueError(
        "Each mood needs at least two examples for stratified splitting."
    )


# -----------------------------
# 4. Encode mood labels
# -----------------------------

label_encoder = LabelEncoder()

label_encoder.fit(MOODS)

y = label_encoder.transform(data["mood"])
texts = data["text"].tolist()

print("\nMood encoding:")
for index, mood in enumerate(label_encoder.classes_):
    print(mood, "=", index)


# -----------------------------
# 5. Tokenize messages
# -----------------------------

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

X = pad_sequences(
    sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)


# -----------------------------
# 6. Split training and test data
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# -----------------------------
# 7. Build LSTM model
# -----------------------------

model = Sequential([
   Embedding(
    input_dim=MAX_WORDS,
    output_dim=EMBEDDING_DIM,
    mask_zero=True
),

    LSTM(64),

    Dropout(0.3),

    Dense(32, activation="relu"),

    Dropout(0.2),

    Dense(len(MOODS), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# -----------------------------
# 8. Train model
# -----------------------------

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

print("\nStarting LSTM training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping],
    verbose=1
)


# -----------------------------
# 9. Evaluate model
# -----------------------------

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

predictions = model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print("\nModel evaluation")
print("Test loss:", round(float(loss), 4))
print("Test accuracy:", round(float(accuracy) * 100, 2), "%")

print("\nClassification report:")

print(
    classification_report(
        y_test,
        predicted_labels,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0
    )
)


# -----------------------------
# 10. Save all model files
# -----------------------------

model.save(os.path.join(MODEL_DIR, "mood_lstm.keras"))

with open(
    os.path.join(MODEL_DIR, "mood_tokenizer.pkl"),
    "wb"
) as file:
    pickle.dump(tokenizer, file)

with open(
    os.path.join(MODEL_DIR, "mood_labels.pkl"),
    "wb"
) as file:
    pickle.dump(label_encoder, file)

with open(
    os.path.join(MODEL_DIR, "model_config.pkl"),
    "wb"
) as file:
    pickle.dump(
        {
            "max_length": MAX_LENGTH,
            "max_words": MAX_WORDS,
            "moods": list(label_encoder.classes_)
        },
        file
    )

print("\nAll model files saved successfully!")

print("models/mood_lstm.keras")
print("models/mood_tokenizer.pkl")
print("models/mood_labels.pkl")
print("models/model_config.pkl")

print("\nLSTM training completed!")

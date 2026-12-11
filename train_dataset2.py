import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import Model

from tensorflow.keras.layers import (

    Input,
    Embedding,
    Conv1D,
    MaxPooling1D,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    GlobalMaxPooling1D,
    Concatenate,
    BatchNormalization
)

from tensorflow.keras.callbacks import (

    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# =========================
# LOAD DATA
# =========================

X_seq_train = np.load(
    "dataset/dataset2/X_seq_train_dataset2.npy"
)

X_seq_test = np.load(
    "dataset/dataset2/X_seq_test_dataset2.npy"
)

X_feat_train = np.load(
    "dataset/dataset2/X_feat_train_dataset2.npy"
)

X_feat_test = np.load(
    "dataset/dataset2/X_feat_test_dataset2.npy"
)

y_train = np.load(
    "dataset/dataset2/y_train_dataset2.npy"
)

y_test = np.load(
    "dataset/dataset2/y_test_dataset2.npy"
)

# =========================
# PARAMETERS
# =========================

MAX_WORDS = 10000
MAX_LEN = 100

# =========================
# SEQUENCE INPUT
# =========================

sequence_input = Input(

    shape=(MAX_LEN,),

    name="sequence_input"
)

x = Embedding(

    input_dim=MAX_WORDS,

    output_dim=128
)(sequence_input)

# =========================
# CNN LAYER
# =========================

x = Conv1D(

    filters=128,

    kernel_size=5,

    activation='relu'
)(x)

x = MaxPooling1D(
    pool_size=2
)(x)

# =========================
# BiLSTM
# =========================

x = Bidirectional(

    LSTM(
        64,
        return_sequences=True
    )
)(x)

# =========================
# GLOBAL POOLING
# =========================

x = GlobalMaxPooling1D()(x)

x = BatchNormalization()(x)

x = Dropout(0.4)(x)

x = Dense(
    64,
    activation='relu'
)(x)

# =========================
# FEATURE INPUT
# =========================

feature_input = Input(

    shape=(X_feat_train.shape[1],),

    name="feature_input"
)

y = Dense(
    64,
    activation='relu'
)(feature_input)

y = BatchNormalization()(y)

y = Dropout(0.3)(y)

y = Dense(
    32,
    activation='relu'
)(y)

# =========================
# CONCATENATION
# =========================

combined = Concatenate()([x, y])

z = Dense(
    128,
    activation='relu'
)(combined)

z = Dropout(0.5)(z)

z = Dense(
    64,
    activation='relu'
)(z)

z = Dropout(0.3)(z)

# =========================
# OUTPUT
# =========================

output = Dense(
    1,
    activation='sigmoid'
)(z)

# =========================
# FINAL MODEL
# =========================

model = Model(

    inputs=[
        sequence_input,
        feature_input
    ],

    outputs=output
)

# =========================
# COMPILE MODEL
# =========================

model.compile(

    loss='binary_crossentropy',

    optimizer='adam',

    metrics=[
        'accuracy'
    ]
)

# =========================
# MODEL SUMMARY
# =========================

model.summary()

# =========================
# CALLBACKS
# =========================

early_stop = EarlyStopping(

    monitor='val_loss',

    patience=3,

    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.5,

    patience=1,

    verbose=1
)

checkpoint = ModelCheckpoint(

    "saved_models/best_model_dataset2.h5",

    monitor='val_loss',
    save_best_only=True,
    mode='min',
    verbose=1
)

# =========================
# TRAIN MODEL
# =========================

history = model.fit(

    [X_seq_train, X_feat_train],

    y_train,

    validation_split=0.2,

    epochs=15,

    batch_size=128,

    callbacks=[

        early_stop,

        reduce_lr,

        checkpoint
    ]
)

# =========================
# EVALUATE
# =========================

loss, accuracy = model.evaluate(

    [X_seq_test, X_feat_test],

    y_test
)
print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

import seaborn as sns

# =========================
# PREDICTIONS
# =========================

y_pred = model.predict(
    [X_seq_test, X_feat_test]
)

y_pred = (
    y_pred > 0.5
).astype(int).flatten()

# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)

# =========================
# CLASSIFICATION REPORT
# =========================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# =========================
# CONFUSION MATRIX GRAPH
# =========================

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=[
        'Legitimate',
        'Phishing'
    ],
    yticklabels=[
        'Legitimate',
        'Phishing'
    ]
)

plt.title(
    "Confusion Matrix"
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "Actual Label"
)

plt.savefig(
    "confusion_matrix_dataset2.png",
    dpi=300
)

plt.show()

# =========================
# SAVE FINAL MODEL
# =========================

model.save(
    "saved_models/phishing_detection_model_dataset2.h5"
)

print(
    "Model saved successfully."
)

# =========================
# PLOT ACCURACY
# =========================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history['accuracy']
)

plt.plot(
    history.history['val_accuracy']
)

plt.title(
    "Model Accuracy"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.legend([
    'Train',
    'Validation'
])

plt.grid(True)

plt.show()
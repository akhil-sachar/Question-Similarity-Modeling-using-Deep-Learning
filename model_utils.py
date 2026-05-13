import tensorflow.keras.backend as K
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, GlobalAveragePooling1D,
    Lambda, Concatenate, BatchNormalization,
    Dense, Dropout
)
from tensorflow.keras.models import Model

MAX_SEQ_LEN = 60
NUM_WORDS = 120407
EMBEDDING_SIZE = 100


def build_model():
    seq1 = Input(shape=(MAX_SEQ_LEN,))
    seq2 = Input(shape=(MAX_SEQ_LEN,))

    embedding = Embedding(
        input_dim=NUM_WORDS,
        output_dim=EMBEDDING_SIZE,
        trainable=False
    )

    x1 = embedding(seq1)
    x2 = embedding(seq2)

    shared_lstm = LSTM(64, return_sequences=True)

    x1 = shared_lstm(x1)
    x2 = shared_lstm(x2)

    x1 = GlobalAveragePooling1D()(x1)
    x2 = GlobalAveragePooling1D()(x2)

    diff = Lambda(
        lambda x: K.abs(x[0] - x[1]),
        output_shape=(64,)
    )([x1, x2])

    merged = Concatenate()([x1, x2, diff])

    merged = BatchNormalization()(merged)
    merged = Dense(128, activation="relu")(merged)
    merged = Dropout(0.3)(merged)
    merged = Dense(64, activation="relu")(merged)
    merged = Dropout(0.2)(merged)

    output = Dense(1, activation="sigmoid")(merged)

    return Model(inputs=[seq1, seq2], outputs=output)


def load_quora_model(weights_path="best_model.keras"):
    model = build_model()
    model.load_weights(weights_path)
    return model
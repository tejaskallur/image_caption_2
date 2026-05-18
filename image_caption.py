import io
import os
import pickle
import random
import tempfile
import numpy as np
import tensorflow as tf

from PIL import Image

from tensorflow.keras.applications.efficientnet import (
    EfficientNetB0,
    preprocess_input
)

from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =========================================================
# PATHS
# =========================================================

IMAGE_FOLDER = r"archive/flickr30k_images/flickr30k_images"

FEATURE_FILE = r"D:\image_features (2)\effinetfeatures.pkl"

ENC_PATH = r"D:\image_features (2)\variables"

DEC_PATH = r"D:\image_features (2)\decoder_tf"

TOKENIZER_PATH = r"D:\image_features (2)\tokenizer (1).pkl"

# =========================================================
# CONFIG
# =========================================================

EMBEDDING_DIM = 200

UNITS = 512

MAX_LEN = 35

BEAM_WIDTH = 3

# =========================================================
# LOAD TOKENIZER
# =========================================================

print("Loading tokenizer...")

with open(TOKENIZER_PATH, "rb") as f:

    tokenizer = pickle.load(f)

vocab_size = len(tokenizer.word_index) + 1

print("Vocabulary size:", vocab_size)

# =========================================================
# LOAD FEATURES
# =========================================================

print("Loading features...")

with open(FEATURE_FILE, "rb") as f:

    img_features = pickle.load(f)

print("Features loaded:", len(img_features))

# =========================================================
# ENCODER
# =========================================================

class CNN_Encoder(tf.keras.Model):

    def __init__(self):

        super().__init__()

        self.fc = tf.keras.layers.Dense(
            EMBEDDING_DIM
        )

    def call(self, x):

        x = self.fc(x)

        x = tf.nn.relu(x)

        return tf.expand_dims(x, 1)

# =========================================================
# ATTENTION
# =========================================================

class BahdanauAttention(tf.keras.Model):

    def __init__(self):

        super().__init__()

        self.W1 = tf.keras.layers.Dense(
            UNITS
        )

        self.W2 = tf.keras.layers.Dense(
            UNITS
        )

        self.V = tf.keras.layers.Dense(1)

    def call(self, features, hidden):

        hidden_with_time_axis = tf.expand_dims(
            hidden,
            1
        )

        score = tf.nn.tanh(
            self.W1(features) +
            self.W2(hidden_with_time_axis)
        )

        attention_weights = tf.nn.softmax(
            self.V(score),
            axis=1
        )

        context_vector = attention_weights * features

        context_vector = tf.reduce_sum(
            context_vector,
            axis=1
        )

        return context_vector

# =========================================================
# DECODER
# =========================================================

class RNN_Decoder(tf.keras.Model):

    def __init__(self):

        super().__init__()

        self.embedding = tf.keras.layers.Embedding(

            vocab_size,

            EMBEDDING_DIM,

            trainable=False
        )

        self.gru = tf.keras.layers.GRU(

            UNITS,

            return_sequences=True,

            return_state=True,

            recurrent_initializer='glorot_uniform'
        )

        self.fc1 = tf.keras.layers.Dense(
            UNITS
        )

        self.dropout = tf.keras.layers.Dropout(
            0.5
        )

        self.fc2 = tf.keras.layers.Dense(
            vocab_size
        )

        self.attention = BahdanauAttention()

    def call(self, x, features, hidden):

        context_vector = self.attention(
            features,
            hidden
        )

        x = self.embedding(x)

        context_vector = tf.expand_dims(
            context_vector,
            1
        )

        context_vector = tf.repeat(
            context_vector,
            repeats=tf.shape(x)[1],
            axis=1
        )

        x = tf.concat(
            [context_vector, x],
            axis=-1
        )

        output, state = self.gru(
            x,
            initial_state=hidden
        )

        x = output[:, -1, :]

        x = self.fc1(x)

        x = self.dropout(x)

        x = self.fc2(x)

        return x, state

# =========================================================
# BUILD MODELS
# =========================================================

print("Building models...")

encoder = CNN_Encoder()

decoder = RNN_Decoder()

dummy_feature = tf.random.uniform(
    (1, 1280)
)

dummy_seq = tf.random.uniform(
    (1, MAX_LEN),
    maxval=vocab_size,
    dtype=tf.int32
)

dummy_hidden = tf.zeros(
    (1, UNITS)
)

_ = decoder(
    dummy_seq,
    encoder(dummy_feature),
    dummy_hidden
)

print("Model built successfully ✅")

# =========================================================
# LOAD CHECKPOINTS
# =========================================================

print("Loading encoder checkpoint...")

encoder.load_weights(
    ENC_PATH
).expect_partial()

print("Encoder loaded ✅")

print("Loading decoder checkpoint...")

decoder.load_weights(
    DEC_PATH
).expect_partial()

print("Decoder loaded ✅")

# =========================================================
# EFFICIENTNET
# =========================================================

print("Loading EfficientNet...")

cnn_model = EfficientNetB0(

    weights="imagenet",

    include_top=False,

    pooling="avg"
)

print("EfficientNet loaded ✅")

# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_feature(img_path):

    img = image.load_img(
        img_path,
        target_size=(224, 224)
    )

    img = image.img_to_array(img)

    img = np.expand_dims(
        img,
        axis=0
    )

    img = preprocess_input(img)

    feature = cnn_model.predict(
        img,
        verbose=0
    )

    return feature

# =========================================================
# BLIP CAPTION GENERATION
# =========================================================

def generate_blip_caption(img_path):

    raw_image = Image.open(
        img_path
    ).convert("RGB")

    inputs = blip_processor(
        raw_image,
        return_tensors="pt"
    )

    output = blip_model.generate(
        **inputs,
        max_new_tokens=30
    )

    caption = blip_processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption.capitalize()

# =========================================================
# CAPTION GENERATION
# =========================================================

def generate_caption_core(feature):

    feature = encoder(feature)

    hidden = tf.zeros((1, UNITS))

    sequences = [
        [["startseq"], 0.0, hidden]
    ]

    for _ in range(MAX_LEN):

        all_candidates = []

        for seq, score, hidden_state in sequences:

            last_word = seq[-1]

            if last_word == "endseq":

                all_candidates.append(
                    [seq, score, hidden_state]
                )

                continue

            token_list = tokenizer.texts_to_sequences(
                [" ".join(seq)]
            )[0]

            token_list = pad_sequences(
                [token_list],
                maxlen=MAX_LEN
            )

            predictions, new_hidden = decoder(
                token_list,
                feature,
                hidden_state
            )

            predictions = tf.nn.softmax(
                predictions[0]
            ).numpy()

            top_ids = np.argsort(
                predictions
            )[-BEAM_WIDTH:]

            for idx in top_ids:

                word = tokenizer.index_word.get(
                    idx,
                    ""
                )

                if word in [
                    "",
                    "startseq",
                    "<unk>"
                ]:
                    continue

                prob = predictions[idx]

                if prob < 0.01:
                    continue

                candidate = [

                    seq + [word],

                    score + np.log(prob + 1e-10),

                    new_hidden
                ]

                all_candidates.append(
                    candidate
                )

        if len(all_candidates) == 0:
            break

        sequences = sorted(

            all_candidates,

            key=lambda x: x[1],

            reverse=True

        )[:BEAM_WIDTH]

    best_seq = sequences[0][0]

    words = [

        w for w in best_seq

        if w not in [
            "startseq",
            "endseq"
        ]
    ]

    sentence = " ".join(words)

    sentence = sentence.capitalize()

    if not sentence.endswith("."):

        sentence += "."

    return sentence

# =========================================================
# GENERATE FROM PATH
# =========================================================

def generate_caption_from_path(img_path):

    feature = extract_feature(
        img_path
    )

    return generate_caption_core(
        feature
    )
# =========================================================
# GENERATE BOTH CAPTIONS
# =========================================================

def generate_comparison_captions(img_path):

    custom_caption = generate_caption_from_path(
        img_path
    )

    blip_caption = generate_blip_caption(
        img_path
    )

    return {

        "custom_caption": custom_caption,

        "blip_caption": blip_caption
    }
# =========================================================
# DATASET IMAGE CAPTION
# =========================================================

def generate_caption_for_dataset_image(img_name):

    feature = np.expand_dims(
        img_features[img_name],
        0
    )

    return generate_caption_core(
        feature
    )

# =========================================================
# RANDOM IMAGE
# =========================================================

def get_random_dataset_image():

    img_name = random.choice(
        list(img_features.keys())
    )

    img_path = os.path.join(
        IMAGE_FOLDER,
        img_name
    )

    return img_name, img_path

# =========================================================
# GENERATE FROM BYTES
# =========================================================

def generate_caption_from_bytes(image_bytes):

    with tempfile.NamedTemporaryFile(

        delete=False,

        suffix=".jpg"

    ) as temp_file:

        temp_file.write(
            image_bytes
        )

        temp_path = temp_file.name

    try:

        return generate_caption_from_path(
            temp_path
        )

    finally:

        if os.path.exists(temp_path):

            os.remove(temp_path)

# =========================================================
# GENERATE FROM PIL
# =========================================================

def generate_caption_from_pil(pil_image):

    buffer = io.BytesIO()

    pil_image.convert("RGB").save(

        buffer,

        format="JPEG"
    )

    return generate_caption_from_bytes(
        buffer.getvalue()
    )

# =========================================================
# MAIN TEST
# =========================================================

# =========================================================
# MAIN TEST
# =========================================================

if __name__ == "__main__":

    print("\nModel loaded successfully ✅")

    image_name, image_path = get_random_dataset_image()

    print("\nRandom image:", image_name)

    result = generate_comparison_captions(
        image_path
    )

    print("\nCustom Model Caption:")

    print(result["custom_caption"])

    print("\nBLIP Caption:")

    print(result["blip_caption"])
    
# =========================================================
# BLIP IMPORTS
# =========================================================

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)

# =========================================================
# LOAD BLIP
# =========================================================

print("Loading BLIP model...")

blip_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

print("BLIP loaded ✅")
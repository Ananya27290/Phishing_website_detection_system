
import re
import pickle
import numpy as np
import pandas as pd

from urllib.parse import urlparse

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    "dataset/dataset2/dataset2.csv"
)
df['label'] = df['label'].astype(int)

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)



# =========================
# DOMAIN EXTRACTION
# =========================

def extract_domain(url):

    try:

        parsed = urlparse(str(url))

        domain = parsed.netloc

        if domain == "":

            domain = parsed.path

        domain = domain.lower()

        domain = re.sub(
            r"^www\.",
            "",
            domain
        )

        return domain

    except:

        return str(url).lower()

# =========================
# CREATE CLEAN URL COLUMN
# =========================

df['clean_url'] = df['url'].apply(
    extract_domain
)

# =========================
# FEATURE EXTRACTION
# =========================

def extract_features(url):

    features = []

    # URL Length
    features.append(len(url))

    # Dot Count
    features.append(url.count('.'))

    # Hyphen Count
    features.append(url.count('-'))

    # Digit Count
    features.append(
        sum(c.isdigit() for c in url)
    )

    # HTTPS Presence
    features.append(
        1 if url.startswith("https")
        else 0
    )

    # Suspicious Keywords
    suspicious_words = [
        'login',
        'verify',
        'secure',
        'update',
        'signin',
        'confirm',
        'password',
        'webscr',
        'cgi-bin'
    ]

    suspicious_count = sum(
        word in url
        for word in suspicious_words
    )

    features.append(suspicious_count)

    # IP Address Detection
    ip_pattern = r'(\d{1,3}\.){3}\d{1,3}'

    features.append(
        1 if re.search(ip_pattern, url)
        else 0
    )

    # @ Symbol
    features.append(
        1 if '@' in url
        else 0
    )

    # Double Slash Redirect
    cleaned_redirect_url = (
        url.replace("https://", "")
           .replace("http://", "")
    )

    features.append(
        cleaned_redirect_url.count('//')
    )

    # URL Shortener
    shorteners = [
        'bit.ly',
        'tinyurl',
        'goo.gl',
        't.co',
        'ow.ly'
    ]

    features.append(
        1 if any(
            s in url
            for s in shorteners
        )
        else 0
    )

    # Suspicious TLD
    suspicious_tlds = [
        '.tk',
        '.xyz',
        '.top',
        '.club',
        '.online',
        '.ru'
    ]

    features.append(
        1 if any(
            tld in url
            for tld in suspicious_tlds
        )
        else 0
    )

    return features

# =========================
# FEATURE MATRIX
# =========================

X_features = np.array(

    df['url'].apply(
        extract_features
    ).tolist()
)

# =========================
# FEATURE NORMALIZATION
# =========================

scaler = StandardScaler()

X_features = scaler.fit_transform(
    X_features
)

# =========================
# SAVE SCALER
# =========================

with open(
    "dataset/dataset2/scaler_dataset2.pkl",
    "wb"
) as f:
    pickle.dump(
        scaler,
        f
    )

# =========================
# TOKENIZATION
# =========================

MAX_WORDS = 10000
MAX_LEN = 100

tokenizer = Tokenizer(

    num_words=MAX_WORDS,

    char_level=True
)

tokenizer.fit_on_texts(
    df['url']
)

X_seq = tokenizer.texts_to_sequences(
    df['url']
)

X_seq = pad_sequences(

    X_seq,

    maxlen=MAX_LEN,

    padding='post'
)

# =========================
# SAVE TOKENIZER
# =========================
with open(
    "dataset/dataset2/tokenizer_dataset2.pkl",
    "wb"
) as f:

    pickle.dump(
        tokenizer,
        f
    )

# =========================
# LABELS
# =========================

y = df['label'].values

# =========================
# TRAIN TEST SPLIT
# =========================

(
    X_seq_train,
    X_seq_test,
    X_feat_train,
    X_feat_test,
    y_train,
    y_test

) = train_test_split(

    X_seq,

    X_features,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)

# =========================
# SAVE DATA
# =========================

np.save(
    "dataset/dataset2/X_seq_train_dataset2.npy",
    X_seq_train
)

np.save(
    "dataset/dataset2/X_seq_test_dataset2.npy",
    X_seq_test
)

np.save(
    "dataset/dataset2/X_feat_train_dataset2.npy",
    X_feat_train
)

np.save(
    "dataset/dataset2/X_feat_test_dataset2.npy",
    X_feat_test
)

np.save(
    "dataset/dataset2/y_train_dataset2.npy",
    y_train
)

np.save(
    "dataset/dataset2/y_test_dataset2.npy",
    y_test
)

print(
    "Preprocessing completed successfully."
)

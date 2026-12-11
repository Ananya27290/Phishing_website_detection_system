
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
    "dataset/malicious_phish.csv"
)

# =========================
# KEEP ONLY NECESSARY CLASSES
# =========================

df = df[
    df['type'].isin([
        'benign',
        'phishing'
    ])
]

# =========================
# CLEAN BENIGN URLS
# =========================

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


pattern = '|'.join(suspicious_words)

benign_clean = df[
    (df['type'] == 'benign') &
    (~df['url'].str.contains(
        pattern,
        case=False,
        na=False
    ))
]

# =========================
# BALANCE DATASET
# =========================

benign_df = benign_clean.sample(
    20000,
    random_state=42
)

phishing_df = df[
    df['type'] == 'phishing'
].sample(
    20000,
    random_state=42
)

df = pd.concat([
    benign_df,
    phishing_df
])

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# =========================
# LABEL ENCODING
# =========================

df['label'] = df['type'].map({

    'benign': 0,

    'phishing': 1
})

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

def extract_features(original_url,clean_url):

    features = []

    # URL Length
    features.append(len(clean_url))

    # Dot Count
    features.append(clean_url.count('.'))

    # Hyphen Count
    features.append(clean_url.count('-'))

    # Digit Count
    features.append(
        sum(c.isdigit() for c in clean_url)
    )

    # HTTPS Presence
    features.append(
        1 if original_url.startswith("https")
        else 0
    )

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
        word in clean_url
        for word in suspicious_words
    )

    features.append(suspicious_count)

    # IP Address Detection
    ip_pattern = r'(\d{1,3}\.){3}\d{1,3}'

    features.append(
        1 if re.search(ip_pattern, original_url)
        else 0
    )

    # @ Symbol
    features.append(
        1 if '@' in original_url
        else 0
    )

    # Double Slash Redirect
    cleaned_redirect_url = (
        original_url.replace("https://", "")
                   .replace("http://", "")
    )

    features.append(
        cleaned_redirect_url.count('//')
    )

    # URL Shortener
    domain = clean_url.split('/')[0]

    shorteners = {
        'bit.ly',
        'tinyurl.com',
        'goo.gl',
        't.co',
        'ow.ly'
    }

    features.append(
        int(domain in shorteners)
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
            tld in clean_url
            for tld in suspicious_tlds
        )
        else 0
    )

    return features

# =========================
# FEATURE MATRIX
# =========================
X_features = np.array([
    extract_features(url, clean_url)
    for url, clean_url in zip(
        df['url'],
        df['clean_url']
    )
])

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
    "saved_models/scaler.pkl",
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
    df['clean_url']
)

X_seq = tokenizer.texts_to_sequences(
    df['clean_url']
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
    "tokenizer/tokenizer.pkl",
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
    "dataset/X_seq_train.npy",
    X_seq_train
)

np.save(
    "dataset/X_seq_test.npy",
    X_seq_test
)

np.save(
    "dataset/X_feat_train.npy",
    X_feat_train
)

np.save(
    "dataset/X_feat_test.npy",
    X_feat_test
)

np.save(
    "dataset/y_train.npy",
    y_train
)

np.save(
    "dataset/y_test.npy",
    y_test
)

print(
    "Preprocessing completed successfully."
)

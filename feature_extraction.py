import os
import numpy as np
import pandas as pd
import scipy.io
from scipy.stats import kurtosis, skew
from scipy.fft import fft

# ==================================================
# PATHS
# ==================================================
RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
OUT_FILE = os.path.join(OUT_DIR, "bearing_features.csv")

# ==================================================
# FEATURE EXTRACTION FUNCTION
# ==================================================
def extract_features(signal):
    # -------- TIME DOMAIN FEATURES --------
    rms = np.sqrt(np.mean(signal ** 2))
    var = np.var(signal)
    kurt = kurtosis(signal)
    sk = skew(signal)
    p2p = np.max(signal) - np.min(signal)
    crest = np.max(np.abs(signal)) / rms
    impulse = np.max(np.abs(signal)) / np.mean(np.abs(signal))
    shape = rms / np.mean(np.abs(signal))

    # -------- FREQUENCY DOMAIN FEATURES --------
    fft_vals = np.abs(fft(signal))
    fft_vals = fft_vals[:len(fft_vals)//2]

    freqs = np.arange(len(fft_vals))

    spectral_centroid = np.sum(freqs * fft_vals) / np.sum(fft_vals)
    spectral_rms = np.sqrt(np.mean(fft_vals ** 2))
    dominant_freq = freqs[np.argmax(fft_vals)]

    return [
        rms, var, kurt, sk, p2p, crest, impulse, shape,
        spectral_centroid, spectral_rms, dominant_freq
    ]
# ==================================================
# LABEL EXTRACTION FROM FILE NAME
# ==================================================
def get_label(filename):
    if filename.startswith("IR"):
        return "Inner_Race_Fault"
    elif filename.startswith("OR"):
        return "Outer_Race_Fault"
    elif filename.startswith("B"):
        return "Ball_Fault"
    elif filename.startswith("Time_Normal"):
        return "Normal"
    else:
        return "Unknown"

# ==================================================
# MAIN PIPELINE
# ==================================================
rows = []

for file in os.listdir(RAW_DIR):
    if not file.endswith(".mat"):
        continue

    # Load .mat file
    mat = scipy.io.loadmat(os.path.join(RAW_DIR, file))

    # Automatically find Drive-End vibration signal
    signal_key = [k for k in mat.keys() if "DE_time" in k][0]
    signal = mat[signal_key].flatten()

    # Segment signal (research-grade practice)
    segment_length = 2048
    total_segments = len(signal) // segment_length

    for i in range(total_segments):
        segment = signal[i * segment_length:(i + 1) * segment_length]
        features = extract_features(segment)
        label = get_label(file)
        rows.append(features + [label])

# ==================================================
# SAVE DATASET
# ==================================================
columns = [
    "RMS", "Variance", "Kurtosis", "Skewness",
    "Peak_to_Peak", "Crest_Factor",
    "Impulse_Factor", "Shape_Factor",
    "Spectral_Centroid", "Spectral_RMS", "Dominant_Frequency",
    "Label"
]

df = pd.DataFrame(rows, columns=columns)

os.makedirs(OUT_DIR, exist_ok=True)
df.to_csv(OUT_FILE, index=False)

print("✅ Feature extraction completed")
print("Total samples generated:", len(df))
print("Total features:", len(columns) - 1)

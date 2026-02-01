import streamlit as st
import numpy as np
import librosa
import noisereduce as nr
import joblib
import soundfile as sf
import io

rf = joblib.load("accent_rf_model_robust.pkl")
scaler = joblib.load("scaler_mfcc_robust.pkl")


TARGET_SR = 16000

st.set_page_config(page_title="Accent Recognition", layout="centered")
st.title("🎙 Real-Time Non-Native Accent Recognition")
st.write("Record 3–5 seconds of clear speech.")

# ----------------------
# Audio utilities
# ----------------------

def clean_audio(signal):
    noise_sample = signal[:int(0.5 * TARGET_SR)]
    return nr.reduce_noise(
        y=signal,
        sr=TARGET_SR,
        y_noise=noise_sample,
        prop_decrease=0.7
    )


def extract_features(signal):
    mfcc = librosa.feature.mfcc(y=signal, sr=TARGET_SR, n_mfcc=26)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    combined = np.vstack([mfcc, delta, delta2])

    return np.hstack([
        np.mean(combined, axis=1),
        np.std(combined, axis=1),
        np.percentile(combined, 25, axis=1),
        np.percentile(combined, 75, axis=1)
    ]).reshape(1, -1)


# ----------------------
# Mic input
# ----------------------

audio_file = st.audio_input("🎙 Record voice")

if audio_file is not None:

    audio_bytes = audio_file.read()
    st.audio(audio_bytes)

    # ✅ Correct WAV decoding
    signal, sr = sf.read(io.BytesIO(audio_bytes))

    # Convert stereo → mono if needed
    if len(signal.shape) > 1:
        signal = np.mean(signal, axis=1)

    # Resample to training rate
    signal = librosa.resample(signal, orig_sr=sr, target_sr=TARGET_SR)

    # Trim silence
    signal, _ = librosa.effects.trim(signal, top_db=25)

    # Normalize loudness
    signal = librosa.util.normalize(signal)

    # Noise reduction
    cleaned = clean_audio(signal)

    # Feature extraction
    features = extract_features(cleaned)
    features = scaler.transform(features)

    # Prediction
    prediction = rf.predict(features)[0]
    probs = rf.predict_proba(features)[0]
    confidence = np.max(probs) * 100

    # ----------------------
    # Display
    # ----------------------

    st.subheader("🎯 Predicted Accent")
    st.success(prediction)
    st.write(f"Confidence: {confidence:.2f}%")

    st.subheader("📊 Probabilities")
    for label, prob in zip(rf.classes_, probs):
        st.write(label)
        st.progress(float(prob))

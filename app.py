import streamlit as st
import os
import soundfile as sf
import torch
import torchaudio.transforms as T
import matplotlib.pyplot as plt
import numpy as np
from src.process_audio import enhance_file

# --- CONFIG ---
st.set_page_config(page_title="ClearWave AI", page_icon="🎙️", layout="wide")

st.title("🎙️ ClearWave: AI Audio Enhancer")
st.markdown("Upload a noisy audio file (or video), and our U-Net will remove the background static.")

# --- SIDEBAR ---
with st.sidebar:
    st.header("Settings")
    st.info("Model: U-Net (Spectrogram Masking)")
    st.success("Status: GPU Active 🟢" if torch.cuda.is_available() else "Status: CPU Mode 🟠")

# --- MAIN APP ---
uploaded_file = st.file_uploader("Drop your file here (.wav, .mp3)", type=["wav", "mp3", "flac"])

if uploaded_file is not None:
    # 1. Save uploaded file temporarily
    os.makedirs("temp", exist_ok=True)
    input_path = os.path.join("temp", uploaded_file.name)
    output_path = os.path.join("temp", "enhanced_" + uploaded_file.name)
    
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # 2. Display Original
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Audio")
        st.audio(input_path)
        
        # Visualize Original Spectrogram
        y, sr = sf.read(input_path)
        
        # --- FIX: Ensure Mono ---
        if y.ndim > 1:
            y = y.mean(axis=1) # Average channels to make it 1D
            
        # Take first 5 seconds
        y = y[:sr*5] if len(y) > sr*5 else y
        
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.specgram(y, Fs=sr, cmap="magma")
        ax.axis('off')
        st.pyplot(fig)

    # 3. The "Magic" Button
    if st.button("✨ Enhance Audio", type="primary"):
        with st.spinner("AI is listening and removing noise..."):
            try:
                # Call your processing script
                enhance_file(input_path, output_path)
                
                # Success!
                st.balloons()
                
                with col2:
                    st.subheader("Enhanced Audio")
                    st.audio(output_path)
                    
                    # Visualize Enhanced Spectrogram
                    y_clean, sr_clean = sf.read(output_path)
                    
                    # --- FIX: Ensure Mono ---
                    if y_clean.ndim > 1:
                        y_clean = y_clean.mean(axis=1)
                        
                    y_clean = y_clean[:sr_clean*5] if len(y_clean) > sr_clean*5 else y_clean
                    
                    fig2, ax2 = plt.subplots(figsize=(10, 3))
                    ax2.specgram(y_clean, Fs=sr_clean, cmap="magma")
                    ax2.axis('off')
                    st.pyplot(fig2)

                    # Download Button
                    with open(output_path, "rb") as f:
                        st.download_button(
                            label="⬇️ Download Clean Audio",
                            data=f,
                            file_name="clearwave_enhanced.wav",
                            mime="audio/wav"
                        )
            except Exception as e:
                st.error(f"Error processing audio: {e}")

else:
    st.info("👇 Try uploading 'output/1_noisy_input.wav' to test it!")
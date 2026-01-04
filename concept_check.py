import torch
import torchaudio
import torchaudio.transforms as T
import matplotlib.pyplot as plt
import soundfile as sf  # <--- NEW: Direct import
import os

# Ensure we have a place to save files
os.makedirs("output", exist_ok=True)

# 1. GENERATE DUMMY AUDIO
# -----------------------
# Settings
SAMPLE_RATE = 22050
DURATION = 4 # seconds

# Create Time axis
t = torch.linspace(0, DURATION, int(SAMPLE_RATE * DURATION))

# Signal: A 440Hz Sine Wave (Pure Tone)
clean_signal = 0.5 * torch.sin(2 * torch.pi * 440 * t)

# Noise: Random static
noise = 0.2 * torch.randn(t.shape)

# Mix them
mixed_audio = clean_signal + noise

# Reshape for PyTorch: [Channels, Time] -> [1, 88200]
mixed_audio = mixed_audio.unsqueeze(0)

# Save using SOUNDFILE directly (Bypassing torchaudio bug)
# .squeeze() removes the "Channels" dimension to make it 1D array
sf.write('output/1_noisy_input.wav', mixed_audio.squeeze().numpy(), SAMPLE_RATE)
print("✅ Generated 'output/1_noisy_input.wav'")


# 2. THE TRANSFORMATION (STFT)
# ----------------------------
n_fft = 1024
hop_length = 512

# Define the Transformer
spectrogram_transform = T.Spectrogram(
    n_fft=n_fft,
    hop_length=hop_length,
    power=None,        
    return_complex=True 
)

# Convert Audio -> Complex Spectrogram
spec_complex = spectrogram_transform(mixed_audio)

print(f"✅ Spectrogram Shape: {spec_complex.shape}")


# 3. VISUALIZE THE "IMAGE"
# ------------------------
spec_mag = spec_complex.abs()
spec_db = T.AmplitudeToDB()(spec_mag)

plt.figure(figsize=(10, 4))
plt.imshow(spec_db[0].numpy(), origin='lower', aspect='auto', cmap='magma')
plt.colorbar(format='%+2.0f dB')
plt.title('What your U-Net will see (Bright line = Signal, Purple haze = Noise)')
plt.xlabel('Time')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('output/2_spectrogram.png')
print("✅ Saved visualization to 'output/2_spectrogram.png'")


# 4. RECONSTRUCTION (ISTFT)
# -------------------------
# Convert Complex Spectrogram -> Audio
inverse_transform = T.InverseSpectrogram(n_fft=n_fft, hop_length=hop_length)

reconstructed_audio = inverse_transform(spec_complex)

# Save result using SOUNDFILE directly
sf.write('output/3_reconstructed.wav', reconstructed_audio.squeeze().numpy(), SAMPLE_RATE)
print("✅ Generated 'output/3_reconstructed.wav'")
import torch
import torchaudio.transforms as T
import soundfile as sf
import numpy as np
import os
from src.model import AudioUNet

# CONFIG
CHUNK_SIZE = 3    # Seconds to process at a time
OVERLAP = 0.5     # Overlap chunks to prevent "clicks" at the edges
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def enhance_file(input_path, output_path):
    print(f"🔄 Processing: {input_path}")
    
    # 1. Load Audio
    # We use SoundFile directly to avoid torchaudio bugs
    audio, sr = sf.read(input_path)
    
    # Convert to Tensor [1, Time]
    audio = torch.tensor(audio).float()
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    else:
        audio = audio.t() # Make it [Channels, Time]
        # For simplicity, if stereo, just take the first channel (Mono)
        audio = audio[0:1, :]

    # 2. Load Model
    model = AudioUNet().to(DEVICE)
    model.load_state_dict(torch.load("models/denoiser_unet.pth", map_location=DEVICE, weights_only=True))
    model.eval()
    
    # 3. Setup Spectrogram Transforms
    n_fft = 1024
    hop_length = 512
    spec_transform = T.Spectrogram(n_fft=n_fft, hop_length=hop_length, power=None, return_complex=True).to(DEVICE)
    inverse_transform = T.InverseSpectrogram(n_fft=n_fft, hop_length=hop_length).to(DEVICE)
    
    # 4. Process in Chunks
    # We will just process the first 10 seconds for a quick test
    # (Processing a full hour takes more logic for stitching)
    MAX_DURATION = 10 # seconds
    num_samples = int(sr * MAX_DURATION)
    if audio.shape[1] > num_samples:
        audio = audio[:, :num_samples]
        
    # Move audio to GPU for processing
    audio = audio.to(DEVICE)
    
    # A. Audio -> Spectrogram
    spec_complex = spec_transform(audio) # [1, Freq, Time]
    spec_mag = spec_complex.abs()
    spec_input = torch.log1p(spec_mag)   # Log scale for the model
    
    # Resize to match model expectations if needed
    # The model expects [Batch, 1, Freq, Time]. 
    # We pass the whole 10s file at once (since it fits in GPU memory easily)
    model_input = spec_input.unsqueeze(1) # Add Channel dim
    
    # B. Inference
    with torch.no_grad():
        mask = model(model_input)
        
    # C. Apply Mask
    # We apply the mask to the Original Complex Spectrogram (Magnitude + Phase)
    # mask is [1, 1, Freq, Time], spec_complex is [1, Freq, Time]
    mask = mask.squeeze(1)
    cleaned_spec_complex = spec_complex * mask
    
# ... (inside src/process_audio.py)

    # D. Spectrogram -> Audio
    cleaned_audio = inverse_transform(cleaned_spec_complex)
    cleaned_audio = cleaned_audio.cpu().squeeze().numpy()

    # --- NEW: STAGE 7 (Volume Boosting) ---
    # 1. Find the loudest peak in the audio
    peak = np.max(np.abs(cleaned_audio))
    
    # 2. If audio exists (peak > 0), boost it to 0.9 (90% volume)
    if peak > 0:
        boost_factor = 0.9 / peak
        cleaned_audio = cleaned_audio * boost_factor
        print(f"🔊 Audio boosted by {boost_factor:.2f}x")
    # --------------------------------------

    sf.write(output_path, cleaned_audio, sr)
    print(f"✨ Enhanced audio saved to: {output_path}")

if __name__ == "__main__":
    # Create a dummy noisy file to test
    # (Or replace this path with a real .wav file you have!)
    os.makedirs("output", exist_ok=True)
    
    # Let's re-use the noisy file we made in Step 1
    input_file = "output/1_noisy_input.wav" 
    
    # If it doesn't exist, we can't run
    if os.path.exists(input_file):
        enhance_file(input_file, "output/enhanced_result.wav")
    else:
        print("⚠️ Please run 'concept_check.py' first to generate a test file, or provide a real path.")
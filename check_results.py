import torch
import matplotlib.pyplot as plt
from src.model import AudioUNet
from src.dataset import AudioDataset
import os
import sys

# Ensure we can find the 'src' module
sys.path.append(os.getcwd())

# Setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Load Model
model = AudioUNet().to(DEVICE)
model.load_state_dict(torch.load("models/denoiser_unet.pth", map_location=DEVICE, weights_only=True))
model.eval()

# Get one sample from the dataset
dataset = AudioDataset(clean_dir="data/clean", duration=3)
noisy, clean = dataset[0]

# Add batch dimension [1, 1, Freq, Time]
input_tensor = noisy.unsqueeze(0).to(DEVICE)

# Run Inference (The AI thinks...)
with torch.no_grad():
    mask = model(input_tensor)
    # Apply the mask: Predicted_Clean = Noisy_Input * Mask
    cleaned = input_tensor * mask

# Visualize
fig, ax = plt.subplots(3, 1, figsize=(10, 10))

# 1. Noisy Input
ax[0].imshow(noisy.squeeze().numpy(), origin='lower', aspect='auto', cmap='magma')
ax[0].set_title("Input: Noisy Spectrogram (Voice + Static)")
ax[0].set_ylabel("Frequency")

# 2. The Mask (The Brain)
# This is what the AI "decided" to keep. 
# White = Voice, Black = Noise.
ax[1].imshow(mask.squeeze().cpu().numpy(), origin='lower', aspect='auto', cmap='gray')
ax[1].set_title("The AI's Mask (White = Keep, Black = Delete)")
ax[1].set_ylabel("Frequency")

# 3. Cleaned Output
ax[2].imshow(cleaned.squeeze().cpu().numpy(), origin='lower', aspect='auto', cmap='magma')
ax[2].set_title("Output: Cleaned Spectrogram")
ax[2].set_ylabel("Frequency")
ax[2].set_xlabel("Time Frame")

plt.tight_layout()
os.makedirs("output", exist_ok=True)
plt.savefig("output/final_result.png")
print("✅ Saved visualization to 'output/final_result.png'")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.dataset import AudioDataset
from src.model import AudioUNet
import os
import time

# --- CONFIGURATION ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4       # How many files to process at once
EPOCHS = 50          # How many times to loop through the dataset
LEARNING_RATE = 0.001
SAVE_DIR = "models"

def train():
    print(f"🚀 Launching Training on: {DEVICE}")
    
    # 1. SETUP DATA
    # We use the dataset we created earlier
    dataset = AudioDataset(clean_dir="data/clean", duration=3)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # 2. SETUP MODEL
    model = AudioUNet().to(DEVICE)
    
    # 3. SETUP OPTIMIZER & LOSS
    # Adam is the standard optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # L1 Loss (Mean Absolute Error) is great for images/audio
    criterion = nn.L1Loss()
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # 4. THE TRAINING LOOP
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for batch_idx, (noisy, clean) in enumerate(loader):
            # Move data to GPU
            noisy = noisy.to(DEVICE)
            clean = clean.to(DEVICE)
            
            # --- FORWARD PASS ---
            # The model predicts a "Mask" (0 to 1)
            mask = model(noisy)
            
            # We apply the mask to the noisy input to get the "Cleaned" guess
            # Predicted_Clean = Input * Mask
            predicted_clean = noisy * mask
            
            # --- CALCULATE ERROR ---
            loss = criterion(predicted_clean, clean)
            
            # --- BACKPROPAGATION (The Learning) ---
            optimizer.zero_grad() # Reset gradients
            loss.backward()       # Calculate new gradients
            optimizer.step()      # Update weights
            
            total_loss += loss.item()

        # Print stats every 5 epochs
        if (epoch+1) % 5 == 0:
            avg_loss = total_loss / len(loader)
            print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.4f}")
            
    total_time = time.time() - start_time
    print(f"✅ Training Complete in {total_time:.1f} seconds!")
    
    # 5. SAVE THE BRAIN
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "denoiser_unet.pth"))
    print(f"💾 Model saved to '{SAVE_DIR}/denoiser_unet.pth'")

if __name__ == "__main__":
    train()
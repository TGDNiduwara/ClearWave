import torch
import torchaudio.transforms as T
import glob
import os
import random
import soundfile as sf # <--- NEW: Direct import

class AudioDataset(torch.utils.data.Dataset):
    def __init__(self, clean_dir, sample_rate=22050, duration=3, n_fft=1024):
        self.clean_files = glob.glob(os.path.join(clean_dir, "*.flac"))
        self.sr = sample_rate
        self.duration = duration
        self.n_fft = n_fft
        
        # Fixed length in samples
        self.num_samples = int(self.sr * self.duration)

    def __len__(self):
        return len(self.clean_files)

    def __getitem__(self, idx):
        # 1. LOAD CLEAN AUDIO (Using SoundFile directly)
        clean_path = self.clean_files[idx]
        
        # Read file (returns numpy array and sample rate)
        wav_numpy, sr = sf.read(clean_path)
        
        # Convert to Tensor
        waveform = torch.tensor(wav_numpy).float()
        
        # Soundfile loads as [Time, Channels], but PyTorch wants [Channels, Time]
        # If stereo, transpose. If mono, add dimension.
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0) # [Time] -> [1, Time]
        else:
            waveform = waveform.t() 

        # Resample if needed
        if sr != self.sr:
            resampler = T.Resample(sr, self.sr)
            waveform = resampler(waveform)

        # 2. CUT / PAD to exact length
        if waveform.shape[1] < self.num_samples:
            pad_amount = self.num_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        else:
            start = random.randint(0, waveform.shape[1] - self.num_samples)
            waveform = waveform[:, start:start+self.num_samples]

        # 3. GENERATE NOISE
        noise = torch.randn_like(waveform)
        noise_level = random.uniform(0.0, 0.4)
        noisy_waveform = waveform + (noise * noise_level)

        # 4. CONVERT TO SPECTROGRAM
        # 'power=None' is deprecated but strict; using return_complex=True is safer
        spec_transform = T.Spectrogram(n_fft=self.n_fft, power=None, return_complex=True)
        
        clean_spec = spec_transform(waveform)
        clean_mag = clean_spec.abs()
        
        noisy_spec = spec_transform(noisy_waveform)
        noisy_mag = noisy_spec.abs()

        # Log Scale
        clean_db = torch.log1p(clean_mag)
        noisy_db = torch.log1p(noisy_mag)

        return noisy_db, clean_db

if __name__ == "__main__":
    # Test the dataset
    dataset = AudioDataset(clean_dir="data/clean")
    print(f"Dataset size: {len(dataset)} samples")
    noisy, clean = dataset[0]
    print(f"Noisy Spectrogram Shape: {noisy.shape}")
    print(f"Clean Spectrogram Shape: {clean.shape}")
import os
import urllib.request
import tarfile

# Config
DATA_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
DEST_FOLDER = "data"
CLEAN_AUDIO_FOLDER = "data/clean"

def download_and_extract():
    # 1. Download the 300MB dataset (It's the smallest standard chunk)
    # If this is too slow, we can switch to a single file download strategy.
    tar_path = os.path.join(DEST_FOLDER, "dev-clean.tar.gz")
    
    if not os.path.exists(tar_path):
        print(f"⬇️  Downloading LibriSpeech (approx 337 MB)... this might take a minute.")
        urllib.request.urlretrieve(DATA_URL, tar_path)
    else:
        print("✅ Zip file already exists.")

    # 2. Extract specific files (we don't need all of them, just flattening the structure)
    print("📦 Extracting audio files...")
    
    # We will extract just the .flac files and move them to data/clean
    if not os.path.exists(CLEAN_AUDIO_FOLDER):
        os.makedirs(CLEAN_AUDIO_FOLDER)

    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        count = 0
        for member in members:
            if member.name.endswith(".flac"):
                # Extract file object
                f = tar.extractfile(member)
                # Write to our clean folder
                with open(os.path.join(CLEAN_AUDIO_FOLDER, os.path.basename(member.name)), 'wb') as out:
                    out.write(f.read())
                count += 1
                if count >= 20: # Limit to 20 files for now to keep it fast
                    break
    
    print(f"✅ Extracted {count} clean voice files to '{CLEAN_AUDIO_FOLDER}'")

if __name__ == "__main__":
    os.makedirs(DEST_FOLDER, exist_ok=True)
    download_and_extract()
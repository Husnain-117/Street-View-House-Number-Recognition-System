"""
Simple SVHN Dataset Downloader
Downloads directly from Stanford URLs
"""

import os
import urllib.request
from pathlib import Path
from tqdm import tqdm

# Official SVHN URLs
SVHN_URLS = {
    'train': 'http://ufldl.stanford.edu/housenumbers/train_32x32.mat',
    'test': 'http://ufldl.stanford.edu/housenumbers/test_32x32.mat',
}

def download_file(url, dest_path):
    """Download file with progress bar"""
    print(f"\nDownloading from {url}...")
    
    class DownloadProgressBar(tqdm):
        def update_to(self, b=1, bsize=1, tsize=None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1) as t:
        urllib.request.urlretrieve(url, filename=dest_path, reporthook=t.update_to)
    
    print(f"✓ Downloaded to {dest_path}")

def main():
    data_dir = Path('data/raw')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("SVHN Dataset Downloader")
    print("=" * 60)
    
    for split, url in SVHN_URLS.items():
        filename = f'{split}_32x32.mat'
        filepath = data_dir / filename
        
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"\n✓ {filename} already exists ({size_mb:.1f} MB)")
            continue
        
        try:
            download_file(url, str(filepath))
        except Exception as e:
            print(f"✗ Error downloading {filename}: {e}")
            print(f"Please download manually from: {url}")
    
    print("\n" + "=" * 60)
    print("Download Complete!")
    print("=" * 60)
    
    # Verify
    print("\nVerifying files:")
    for split in ['train', 'test']:
        filepath = data_dir / f'{split}_32x32.mat'
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"  ✓ {split}_32x32.mat ({size_mb:.1f} MB)")
        else:
            print(f"  ✗ {split}_32x32.mat - MISSING")

if __name__ == '__main__':
    main()

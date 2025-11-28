"""
Download SVHN Dataset
Supports both Format 1 (full images) and Format 2 (cropped digits)
"""

import os
import sys
import gdown
import zipfile
import tarfile
from pathlib import Path
from tqdm import tqdm
import urllib.request


# Official SVHN URLs (Format 2 - cropped digits)
SVHN_URLS = {
    'train': 'http://ufldl.stanford.edu/housenumbers/train_32x32.mat',
    'test': 'http://ufldl.stanford.edu/housenumbers/test_32x32.mat',
    'extra': 'http://ufldl.stanford.edu/housenumbers/extra_32x32.mat'
}

# Google Drive folder ID from user
GDRIVE_FOLDER_ID = '1bIEXaPVQeRsWSq3zc8HtvBSXfYA1oqSv'


def download_from_url(url: str, dest_path: str, desc: str = None):
    """Download file from URL with progress bar"""
    
    class DownloadProgressBar(tqdm):
        def update_to(self, b=1, bsize=1, tsize=None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=desc) as t:
        urllib.request.urlretrieve(url, filename=dest_path, reporthook=t.update_to)


def download_svhn_format2(data_dir: str = 'data/raw'):
    """
    Download SVHN Format 2 (cropped 32x32 digits)
    
    Args:
        data_dir: Directory to save data
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Downloading SVHN Format 2 (Cropped Digits)")
    print("=" * 60)
    
    for split, url in SVHN_URLS.items():
        filename = f'{split}_32x32.mat'
        filepath = data_dir / filename
        
        if filepath.exists():
            print(f"✓ {filename} already exists, skipping...")
            continue
        
        print(f"\nDownloading {filename}...")
        try:
            download_from_url(url, str(filepath), desc=filename)
            print(f"✓ Downloaded {filename}")
        except Exception as e:
            print(f"✗ Failed to download {filename}: {e}")
            print("  Trying alternative method...")
            
            # Try with gdown as backup
            try:
                # Construct direct download link
                gdown.download(url, str(filepath), quiet=False)
            except:
                print(f"  Could not download {filename}. Please download manually from:")
                print(f"  {url}")
    
    print("\n" + "=" * 60)
    print("Download complete!")
    print(f"Data saved to: {data_dir.absolute()}")
    print("=" * 60)


def download_from_gdrive(folder_id: str, data_dir: str = 'data/raw'):
    """
    Download data from Google Drive folder
    
    Args:
        folder_id: Google Drive folder ID
        data_dir: Directory to save data
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Downloading from Google Drive")
    print("=" * 60)
    
    url = f'https://drive.google.com/drive/folders/{folder_id}'
    
    try:
        # Download entire folder
        gdown.download_folder(url, output=str(data_dir), quiet=False)
        print(f"\n✓ Downloaded data to {data_dir}")
    except Exception as e:
        print(f"✗ Failed to download from Google Drive: {e}")
        print("\nPlease download manually from:")
        print(f"  {url}")
        print(f"\nAnd extract to: {data_dir.absolute()}")


def verify_data(data_dir: str = 'data/raw'):
    """Verify downloaded data"""
    data_dir = Path(data_dir)
    
    print("\n" + "=" * 60)
    print("Verifying Data")
    print("=" * 60)
    
    required_files = ['train_32x32.mat', 'test_32x32.mat']
    optional_files = ['extra_32x32.mat']
    
    all_good = True
    
    for f in required_files:
        filepath = data_dir / f
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"✓ {f} ({size_mb:.1f} MB)")
        else:
            print(f"✗ {f} - MISSING")
            all_good = False
    
    for f in optional_files:
        filepath = data_dir / f
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"✓ {f} ({size_mb:.1f} MB) [optional]")
        else:
            print(f"○ {f} - not found [optional]")
    
    print("=" * 60)
    
    if all_good:
        print("✓ All required files present!")
    else:
        print("✗ Some required files are missing.")
        print("  Please download them manually or run this script again.")
    
    return all_good


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Download SVHN Dataset')
    parser.add_argument('--data-dir', type=str, default='data/raw',
                       help='Directory to save data')
    parser.add_argument('--source', type=str, default='official',
                       choices=['official', 'gdrive'],
                       help='Download source: official (Stanford) or gdrive')
    parser.add_argument('--include-extra', action='store_true',
                       help='Also download extra training data (~1.3GB)')
    
    args = parser.parse_args()
    
    if args.source == 'official':
        if not args.include_extra:
            # Remove extra from download list
            SVHN_URLS.pop('extra', None)
        download_svhn_format2(args.data_dir)
    else:
        download_from_gdrive(GDRIVE_FOLDER_ID, args.data_dir)
    
    verify_data(args.data_dir)


if __name__ == '__main__':
    main()

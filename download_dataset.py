"""
Script to download and extract the MovieLens ml-latest-small dataset.
Source: https://grouplens.org/datasets/movielens/
~100K ratings, ~9K movies, ~600 users
"""

import os
import zipfile
import subprocess
import sys

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
ZIP_PATH = os.path.join(DATA_DIR, "ml-latest-small.zip")


def download_with_urllib(url, dest):
    """Try downloading with urllib, handling SSL issues."""
    import urllib.request
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    urllib.request.install_opener(opener)
    urllib.request.urlretrieve(url, dest)


def download_with_curl(url, dest):
    """Fallback: download with curl."""
    subprocess.run(["curl", "-L", "-k", "-o", dest, url], check=True)


def download_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)

    # Check if already extracted
    if os.path.exists(os.path.join(DATA_DIR, "ml-latest-small", "ratings.csv")):
        print("✅ Dataset already exists in data/ml-latest-small/")
        return

    print(f"⬇️  Downloading MovieLens dataset from:\n   {DATASET_URL}")

    try:
        download_with_urllib(DATASET_URL, ZIP_PATH)
    except Exception as e:
        print(f"   ⚠️  urllib failed ({e}), trying curl...")
        try:
            download_with_curl(DATASET_URL, ZIP_PATH)
        except Exception as e2:
            print(f"   ❌ curl also failed: {e2}")
            sys.exit(1)

    print("✅ Download complete!")

    print("📦 Extracting...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall(DATA_DIR)
    print("✅ Extraction complete!")

    # Cleanup zip
    os.remove(ZIP_PATH)
    print(f"🗑️  Removed zip file. Dataset ready at: data/ml-latest-small/")


if __name__ == "__main__":
    download_dataset()

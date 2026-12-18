from pathlib import Path
from urllib.request import urlretrieve
import tarfile

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARCHIVE = DATA_DIR / "aclImdb_v1.tar.gz"
URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"

def main():
    DATA_DIR.mkdir(exist_ok=True)
    target = DATA_DIR / "aclImdb"
    if target.exists() and (target / "train").exists() and (target / "test").exists():
        print(f"Dataset already exists: {target}")
        return
    if not ARCHIVE.exists():
        print("Downloading IMDb dataset (~84 MB). Please wait...")
        urlretrieve(URL, ARCHIVE)
    print("Extracting dataset...")
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        tar.extractall(DATA_DIR, filter="data")
    print(f"Dataset ready: {target}")
    print("Expected structure: aclImdb/train/{pos,neg} and aclImdb/test/{pos,neg}")

if __name__ == "__main__":
    main()

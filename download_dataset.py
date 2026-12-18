from pathlib import Path
from urllib.request import urlretrieve
import tarfile

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
ARCHIVE = DATA_DIR / "aclImdb_v1.tar.gz"

URL = (
    "https://ai.stanford.edu/~amaas/data/sentiment/"
    "aclImdb_v1.tar.gz"
)


def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    target = DATA_DIR / "aclImdb"

    if (
        (target / "train" / "pos").exists()
        and (target / "train" / "neg").exists()
        and (target / "test" / "pos").exists()
        and (target / "test" / "neg").exists()
    ):
        print("IMDb dataset already exists.")
        return

    if not ARCHIVE.exists():

        print("Downloading IMDb dataset...")

        urlretrieve(URL, ARCHIVE)

        print("Download completed.")

    print("Extracting dataset...")

    with tarfile.open(ARCHIVE, "r:gz") as tar:
        tar.extractall(DATA_DIR, filter="data")

    print("Dataset is ready!")


if __name__ == "__main__":
    main()

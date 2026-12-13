"""Download the benchmark CSVs and verify them against the published evidence."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASET = "haoxianc/jp797498e_twitter-entity-sentiment-analysis"
REVISION = "046dc3dc0653765c2ad4c133706b3683b61564e2"
FILES = {
    "twitter_training.csv": "68ebaee4f44bda5de49b96b5e5630184f1af894970b994aa6bb0aa5e1dbfe9a0",
    "twitter_validation.csv": "f06b0791cca4c977bdf5093678a704ba97fcb7fc592c963c45424346f80136f1",
}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download_file(name: str, expected_hash: str) -> None:
    destination = DATA_DIR / name
    if destination.exists():
        if sha256(destination) != expected_hash:
            raise ValueError(f"Checksum mismatch for {destination}. Move it before downloading.")
        print(f"Verified {name}")
        return

    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
    with tempfile.TemporaryDirectory(dir=DATA_DIR, prefix=".download-") as temp_dir:
        temp_path = Path(temp_dir) / name
        with urlopen(url, timeout=60) as response, temp_path.open("wb") as pending:
            shutil.copyfileobj(response, pending)
        if sha256(temp_path) != expected_hash:
            raise ValueError(f"Checksum mismatch for downloaded {name}.")
        temp_path.replace(destination)
    print(f"Downloaded and verified {name}")


if __name__ == "__main__":
    try:
        DATA_DIR.mkdir(exist_ok=True)
        for filename, checksum in FILES.items():
            download_file(filename, checksum)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error

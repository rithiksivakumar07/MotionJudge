
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = Path("data/raw/mlists_corrected.zip")
TARGET = "mlists/mlist_mdmfull_val_corrected.pth"
OUTPUT = Path("data/processed")

def main():
    if not ARCHIVE.exists():
        raise FileNotFoundError(f"Missing archive: {ARCHIVE}")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with ZipFile(ARCHIVE, "r") as archive:
        if TARGET not in archive.namelist():
            raise FileNotFoundError(f"File not found inside ZIP: {TARGET}")

        print("Extracting validation dataset...")

        destination = archive.extract(TARGET, OUTPUT)

        print(f"Extraction successful: {destination}")
        print(
            f"Extracted size: "
            f"{Path(destination).stat().st_size / (1024**2):.2f} MB"
        )

if __name__ == "__main__":
    main()

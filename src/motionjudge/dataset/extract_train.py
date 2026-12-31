
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = Path("data/raw/mlists_corrected.zip")
TARGET = "mlists/mlist_mdmfull_train_corrected.pth"
OUTPUT = Path("data/processed")

def main():
    if not ARCHIVE.exists():
        raise FileNotFoundError(ARCHIVE)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with ZipFile(ARCHIVE, "r") as archive:
        if TARGET not in archive.namelist():
            raise FileNotFoundError(TARGET)

        print("Extracting MDM training dataset...")

        destination = archive.extract(TARGET, OUTPUT)

        print("Extraction complete:", destination)
        print(
            "File size:",
            round(
                Path(destination).stat().st_size / (1024**3),
                2
            ),
            "GB"
        )

if __name__ == "__main__":
    main()

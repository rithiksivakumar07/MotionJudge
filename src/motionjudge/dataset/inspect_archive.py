
from pathlib import Path
from zipfile import ZipFile


def main():
    archive_path = Path("data/raw/mlists_corrected.zip")

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Archive not found: {archive_path}"
        )

    print("MOTIONPERCEPT ARCHIVE INSPECTION")
    print("=" * 60)
    print(f"Archive size: {archive_path.stat().st_size / (1024**2):.2f} MB")

    with ZipFile(archive_path, "r") as archive:
        files = [
            item for item in archive.infolist()
            if not item.is_dir()
        ]

        print(f"\nTotal files: {len(files)}")

        print("\nFile types:")

        extensions = {}

        for item in files:
            suffix = Path(item.filename).suffix.lower() or "[none]"
            extensions[suffix] = extensions.get(suffix, 0) + 1

        for suffix, count in sorted(extensions.items()):
            print(f"{suffix}: {count}")

        print("\nFirst 40 files:")

        for item in files[:40]:
            print(
                f"{item.filename} "
                f"({item.file_size / (1024**2):.2f} MB)"
            )

        report = Path("reports/archive_contents.txt")
        report.parent.mkdir(parents=True, exist_ok=True)

        with report.open("w", encoding="utf-8") as output:
            for item in files:
                output.write(
                    f"{item.filename}\t{item.file_size}\n"
                )

        print(f"\nFull inventory saved to: {report}")


if __name__ == "__main__":
    main()


from huggingface_hub import HfApi
from pathlib import Path

REPO_ID = "littlekoyo/MotionPercept"


def main():
    api = HfApi()

    print("Connecting to MotionPercept repository...")

    info = api.dataset_info(
        repo_id=REPO_ID,
        files_metadata=True
    )

    print("\nMOTIONPERCEPT DATASET INVENTORY")
    print("=" * 55)

    total_size = 0

    for file in info.siblings:
        filename = file.rfilename
        size = getattr(file, "size", None)

        if size is not None:
            total_size += size
            size_gb = size / (1024 ** 3)
            print(f"{filename} | {size_gb:.3f} GB")
        else:
            print(f"{filename} | Size unavailable")

    print("=" * 55)
    print(f"Total reported size: {total_size / (1024 ** 3):.3f} GB")

    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)

    report_path = report_dir / "motionpercept_inventory.txt"

    with report_path.open("w", encoding="utf-8") as report:
        for file in info.siblings:
            report.write(f"{file.rfilename}\n")

    print(f"\nInventory saved to: {report_path}")


if __name__ == "__main__":
    main()

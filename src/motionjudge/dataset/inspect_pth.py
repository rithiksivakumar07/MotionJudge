
from pathlib import Path
import torch


DATASET_PATH = Path(
    "data/processed/mlists/mlist_mdmfull_val_corrected.pth"
)


def inspect_object(obj, name="root", depth=0, max_depth=3):
    """Print the structure of a loaded PyTorch dataset."""

    indent = "  " * depth

    if isinstance(obj, torch.Tensor):
        print(f"{indent}{name}: Tensor")
        print(f"{indent}  Shape: {tuple(obj.shape)}")
        print(f"{indent}  Dtype: {obj.dtype}")
        print(f"{indent}  Device: {obj.device}")

        if obj.numel() > 0 and (
            obj.is_floating_point() or obj.is_complex()
        ):
            finite = torch.isfinite(obj)
            print(f"{indent}  All finite: {finite.all().item()}")

            if finite.any():
                valid_values = obj[finite]
                print(f"{indent}  Min: {valid_values.min().item()}")
                print(f"{indent}  Max: {valid_values.max().item()}")

        return

    if isinstance(obj, dict):
        print(f"{indent}{name}: Dictionary")
        print(f"{indent}  Number of keys: {len(obj)}")

        if depth < max_depth:
            for key, value in list(obj.items())[:12]:
                inspect_object(
                    value,
                    name=str(key),
                    depth=depth + 1,
                    max_depth=max_depth
                )
        return

    if isinstance(obj, (list, tuple)):
        print(f"{indent}{name}: {type(obj).__name__}")
        print(f"{indent}  Length: {len(obj)}")

        if depth < max_depth and len(obj) > 0:
            for index, value in enumerate(obj[:3]):
                inspect_object(
                    value,
                    name=f"item_{index}",
                    depth=depth + 1,
                    max_depth=max_depth
                )
        return

    print(f"{indent}{name}: {type(obj).__name__}")

    if isinstance(obj, (str, int, float, bool)):
        print(f"{indent}  Value: {obj}")


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    print("Loading MotionPercept validation dataset...")
    print(f"File size: {DATASET_PATH.stat().st_size / (1024**2):.2f} MB")

    # Use safe loading. Do not disable weights_only protection.
    data = torch.load(
        DATASET_PATH,
        map_location="cpu",
        weights_only=True
    )

    print("\nDATASET STRUCTURE")
    print("=" * 55)

    inspect_object(data)

    print("\nInspection completed successfully.")


if __name__ == "__main__":
    main()

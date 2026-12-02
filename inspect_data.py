import numpy as np
from pathlib import Path

path = Path(
    "5_HCS_Data/preprocessed_seed0/quantile_seed0.npz"
)

with np.load(path, allow_pickle=False) as data:
    print("Available arrays:", data.files)

    for key in data.files:
        print("\nArray:", key)

        try:
            arr = data[key]
            print("Shape:", arr.shape)
            print("Type:", arr.dtype)

            if arr.ndim == 1:
                print("First values:", arr[:25])

        except ValueError as e:
            print(e)

readme = path.parent / "README.txt"

if readme.exists():
    print("\nDATASET DOCUMENTATION:")
    print(readme.read_text(encoding="utf-8"))
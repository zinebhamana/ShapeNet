
import os
import numpy as np
import json

ROOT = r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"

print("========== DATASET INSPECTION ==========")

# 1. Read category mapping
mapping_path = os.path.join(
    ROOT, "synsetoffset2category.txt"
)

with open(mapping_path, "r") as f:
    print("\nCATEGORIES:")
    print(f.read())

# 2. Inspect one airplane file
airplane_dir = os.path.join(ROOT, "02691156")

txt_files = [
    f for f in os.listdir(airplane_dir)
    if f.endswith(".txt")
]

sample_file = os.path.join(
    airplane_dir, txt_files[0]
)

data = np.loadtxt(sample_file)

print("\n========== SAMPLE FILE ==========")
print("File:", txt_files[0])
print("Shape:", data.shape)
print("First 5 rows:")
print(data[:5])

print("\nNumber of columns:", data.shape[1])

if data.shape[1] >= 7:
    labels = data[:, 6].astype(int)
    print("Unique part labels:", np.unique(labels))
    print("Number of points:", len(data))

# 3. Inspect train/validation/test split
split_dir = os.path.join(ROOT, "train_test_split")

for split in ["train", "val", "test"]:

    path = os.path.join(
        split_dir,
        f"shuffled_{split}_file_list.json"
    )

    with open(path, "r") as f:
        ids = json.load(f)

    print(f"\n{split.upper()} objects:", len(ids))
    print("First entries:", ids[:3])

print("\n========== INSPECTION FINISHED ==========")

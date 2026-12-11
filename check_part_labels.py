
import numpy as np
from collections import defaultdict

from dataset import ShapeNetPartDataset, CATEGORY_PARTS

dataset = ShapeNetPartDataset(
    split="train",
    augment=False
)

invalid_counts = defaultdict(int)
category_counts = defaultdict(int)
examples = defaultdict(list)

for file_path, category_name in dataset.samples:

    labels = np.loadtxt(
        file_path,
        usecols=6,
        dtype=np.float32
    ).astype(np.int64)

    actual_parts = set(np.unique(labels).tolist())
    valid_parts = set(CATEGORY_PARTS[category_name])

    invalid_parts = actual_parts - valid_parts

    category_counts[category_name] += 1

    if invalid_parts:
        invalid_counts[category_name] += 1

        if len(examples[category_name]) < 3:
            examples[category_name].append(
                (file_path, sorted(actual_parts),
                 sorted(invalid_parts))
            )

print("\n========== FULL LABEL AUDIT ==========")

total_invalid = sum(invalid_counts.values())

print("Total training objects:", len(dataset))
print("Objects with unexpected labels:", total_invalid)

print("\nResults by category:")

for category_name in CATEGORY_PARTS:

    count = invalid_counts[category_name]
    total = category_counts[category_name]

    print(
        f"{category_name:12s}: "
        f"{count}/{total} objects with unexpected labels"
    )

    for path, actual, invalid in examples[category_name]:
        print("  Example:", path)
        print("  Actual labels:", actual)
        print("  Unexpected labels:", invalid)

print("\n========== AUDIT FINISHED ==========")


import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset


# Update this path if your dataset is stored elsewhere.
ROOT = (
    r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"
)

NUM_POINTS = 1024

# Official ShapeNetPart category-to-part mapping.
CATEGORY_PARTS = {
    "Airplane":   [0, 1, 2, 3],
    "Bag":        [4, 5],
    "Cap":        [6, 7],
    "Car":        [8, 9, 10, 11],
    "Chair":      [12, 13, 14],
    "Earphone":   [15, 16, 17],
    "Guitar":     [18, 19, 20],
    "Knife":      [21, 22],
    "Lamp":       [23, 24, 25, 26],
    "Laptop":     [27, 28],
    "Motorbike":  [29, 30, 31, 32, 33, 34],
    "Mug":        [35, 36],
    "Pistol":     [37, 38, 39],
    "Rocket":     [40, 41, 42],
    "Skateboard": [43, 44, 45],
    "Table":      [46, 47, 48, 49],
}


class ShapeNetPartDataset(Dataset):

    def __init__(self, root=ROOT, split="train",
                 num_points=NUM_POINTS, augment=False):

        self.root = root
        self.num_points = num_points
        self.augment = augment

        # Read category names and their ShapeNet IDs.
        category_file = os.path.join(
            root, "synsetoffset2category.txt"
        )

        self.categories = {}

        with open(category_file, "r") as f:
            for line in f:
                name, synset_id = line.strip().split()
                self.categories[name] = synset_id

        # Assign an integer index to each category.
        self.category_to_index = {
            name: index
            for index, name in enumerate(self.categories.keys())
        }

        # Read the selected split.
        split_file = os.path.join(
            root,
            "train_test_split",
            f"shuffled_{split}_file_list.json"
        )

        with open(split_file, "r") as f:
            split_items = json.load(f)

        self.samples = []

        for item in split_items:

            # Example:
            # shape_data/02691156/object_uuid
            parts = item.replace("\\", "/").split("/")

            synset_id = parts[-2]
            object_id = parts[-1]

            # Find the category name.
            category_name = next(
                name for name, sid in self.categories.items()
                if sid == synset_id
            )

            file_path = os.path.join(
                root, synset_id, object_id + ".txt"
            )

            if not os.path.isfile(file_path):
                raise FileNotFoundError(file_path)

            self.samples.append(
                (file_path, category_name)
            )

        print(
            f"{split.upper()} dataset loaded: "
            f"{len(self.samples)} objects"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        file_path, category_name = self.samples[index]

        # Load XYZ, normals, and part labels.
        data = np.loadtxt(file_path).astype(np.float32)

        points = data[:, 0:3]
        labels = data[:, 6].astype(np.int64)

        # Normalize the point cloud.
        points = points - np.mean(points, axis=0)
        scale = np.max(np.linalg.norm(points, axis=1))
        points = points / max(scale, 1e-8)

        # Random sampling for training.
        if self.augment:
            indices = np.random.choice(
                len(points),
                self.num_points,
                replace=(len(points) < self.num_points)
            )
        else:
            # Deterministic sampling for validation and testing.
            if len(points) >= self.num_points:
                indices = np.linspace(
                    0, len(points) - 1,
                    self.num_points
                ).astype(np.int64)
            else:
                indices = np.concatenate([
                    np.arange(len(points)),
                    np.random.RandomState(index).choice(
                        len(points),
                        self.num_points - len(points),
                        replace=True
                    )
                ])

        points = points[indices]
        labels = labels[indices]

        # Training augmentation: rotation around the Z axis.
        if self.augment:

            angle = np.random.uniform(0, 2 * np.pi)

            rotation = np.array([
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle),  np.cos(angle), 0],
                [0,              0,             1]
            ], dtype=np.float32)

            points = points @ rotation.T

            # Small random jitter.
            points += np.random.normal(
                0, 0.01, points.shape
            ).astype(np.float32)

        category_index = self.category_to_index[category_name]

        return (
            torch.tensor(points, dtype=torch.float32),
            torch.tensor(category_index, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long)
        )

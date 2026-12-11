
import torch
import numpy as np
from torch.utils.data import DataLoader

from dataset import ShapeNetPartDataset
from pointnet_seg import PointNetPartSegmentation


# -----------------------------
# CONFIGURATION
# -----------------------------

ROOT = r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"

CHECKPOINT = "checkpoints/best_pointnet_seg.pth"

NUM_POINTS = 1024
BATCH_SIZE = 16
NUM_PARTS = 50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# LOAD TEST DATASET
# -----------------------------

test_dataset = ShapeNetPartDataset(
    root=ROOT,
    split="test",
    num_points=NUM_POINTS,
    augment=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test objects:", len(test_dataset))
print("Device:", DEVICE)


# -----------------------------
# LOAD MODEL
# -----------------------------

category_names = list(test_dataset.category_to_index.keys())

model = PointNetPartSegmentation(category_names).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

# Supports either a raw state_dict or a checkpoint dictionary
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()


# -----------------------------
# EVALUATION
# -----------------------------

total_correct = 0
total_points = 0

instance_ious = []
category_ious = {name: [] for name in category_names}

with torch.no_grad():

    for points, categories, labels in test_loader:

        points = points.to(DEVICE)
        categories = categories.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(points, categories)
        predictions = outputs.argmax(dim=2)

        # Point-wise accuracy
        total_correct += (predictions == labels).sum().item()
        total_points += labels.numel()

        # IoU for each object
        for i in range(points.size(0)):

            category_index = categories[i].item()
            category_name = category_names[category_index]

            target = labels[i].cpu().numpy()
            pred = predictions[i].cpu().numpy()

            # Parts belonging to this object's category
            if hasattr(test_dataset, "category_to_parts"):
                valid_parts = test_dataset.category_to_parts[category_name]
            else:
                # Standard ShapeNetPart category-to-part mapping
                valid_parts = {
                    "Airplane": [0, 1, 2, 3],
                    "Bag": [4, 5],
                    "Cap": [6, 7],
                    "Car": [8, 9, 10, 11],
                    "Chair": [12, 13, 14],
                    "Earphone": [15, 16, 17],
                    "Guitar": [18, 19, 20],
                    "Knife": [21, 22],
                    "Lamp": [23, 24, 25, 26],
                    "Laptop": [27, 28],
                    "Motorbike": [29, 30, 31, 32, 33, 34],
                    "Mug": [35, 36],
                    "Pistol": [37, 38, 39],
                    "Rocket": [40, 41, 42],
                    "Skateboard": [43, 44, 45],
                    "Table": [46, 47, 48, 49]
                }[category_name]

            part_ious = []

            for part in valid_parts:
                intersection = np.sum((pred == part) & (target == part))
                union = np.sum((pred == part) | (target == part))

                if union == 0:
                    part_ious.append(1.0)
                else:
                    part_ious.append(intersection / union)

            object_iou = np.mean(part_ious)

            instance_ious.append(object_iou)
            category_ious[category_name].append(object_iou)


# -----------------------------
# FINAL RESULTS
# -----------------------------

point_accuracy = total_correct / total_points

instance_miou = np.mean(instance_ious)

category_miou = np.mean([
    np.mean(values)
    for values in category_ious.values()
    if len(values) > 0
])

print("\n========== TEST RESULTS ==========")

print(f"Point-wise Accuracy: {point_accuracy * 100:.2f}%")
print(f"Instance mIoU:       {instance_miou * 100:.2f}%")
print(f"Category mIoU:       {category_miou * 100:.2f}%")

print("\n========== CATEGORY RESULTS ==========")

for category, values in category_ious.items():
    if values:
        print(f"{category:12s}: {np.mean(values) * 100:.2f}%")

print("\nTest evaluation completed!")

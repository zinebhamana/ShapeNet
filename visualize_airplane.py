
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from dataset import ShapeNetPartDataset
from pointnet_seg import PointNetPartSegmentation

ROOT = r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"
CHECKPOINT = "checkpoints/best_pointnet_seg.pth"
OUTPUT_DIR = "segmentation_visualizations"

NUM_POINTS = 1024
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load test dataset
dataset = ShapeNetPartDataset(
    root=ROOT,
    split="test",
    num_points=NUM_POINTS,
    augment=False
)

category_names = list(dataset.category_to_index.keys())

# Find Airplane category
category_index = dataset.category_to_index["Airplane"]

sample_index = None

for i in range(len(dataset)):
    _, category, _ = dataset[i]

    if category.item() == category_index:
        sample_index = i
        break

if sample_index is None:
    raise RuntimeError("No airplane found in test dataset.")

print("Airplane sample index:", sample_index)

# Load model
model = PointNetPartSegmentation(category_names).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()

# Get airplane
points, category, labels = dataset[sample_index]

with torch.no_grad():
    outputs = model(
        points.unsqueeze(0).to(DEVICE),
        category.unsqueeze(0).to(DEVICE)
    )
    predictions = outputs.argmax(dim=2).squeeze(0).cpu().numpy()

points = points.numpy()
labels = labels.numpy()

accuracy = np.mean(predictions == labels) * 100

print(f"Airplane point accuracy: {accuracy:.2f}%")

# Plot
colors = plt.cm.tab20(np.linspace(0, 1, 20))

fig = plt.figure(figsize=(18, 6))

ax1 = fig.add_subplot(131, projection="3d")
ax1.scatter(
    points[:, 0], points[:, 1], points[:, 2],
    c=colors[labels % 20], s=6
)
ax1.set_title("Airplane - Ground Truth")

ax2 = fig.add_subplot(132, projection="3d")
ax2.scatter(
    points[:, 0], points[:, 1], points[:, 2],
    c=colors[predictions % 20], s=6
)
ax2.set_title("Airplane - Prediction")

ax3 = fig.add_subplot(133, projection="3d")
correct = predictions == labels

ax3.scatter(
    points[correct, 0], points[correct, 1], points[correct, 2],
    c="green", s=6, label="Correct"
)
ax3.scatter(
    points[~correct, 0], points[~correct, 1], points[~correct, 2],
    c="red", s=6, label="Incorrect"
)
ax3.set_title("Airplane - Errors")
ax3.legend()

fig.suptitle(f"Airplane Segmentation - Accuracy: {accuracy:.2f}%")
plt.tight_layout()

output_path = os.path.join(OUTPUT_DIR, "airplane_segmentation.png")
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Saved:", output_path)

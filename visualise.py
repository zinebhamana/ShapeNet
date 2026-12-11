
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from dataset import ShapeNetPartDataset
from pointnet_seg import PointNetPartSegmentation


# -----------------------------
# CONFIGURATION
# -----------------------------

ROOT = r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"

CHECKPOINT = "checkpoints/best_pointnet_seg.pth"

NUM_POINTS = 1024

# Change this number to visualize another test object
SAMPLE_INDEX = 0

OUTPUT_DIR = "segmentation_visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

category_names = list(test_dataset.category_to_index.keys())

print("Test dataset loaded:", len(test_dataset), "objects")


# -----------------------------
# LOAD MODEL
# -----------------------------

model = PointNetPartSegmentation(category_names).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully!")


# -----------------------------
# GET ONE TEST OBJECT
# -----------------------------

points, category, labels = test_dataset[SAMPLE_INDEX]

points_input = points.unsqueeze(0).to(DEVICE)
category_input = category.unsqueeze(0).to(DEVICE)

with torch.no_grad():
    outputs = model(points_input, category_input)
    predictions = outputs.argmax(dim=2)

predictions = predictions.squeeze(0).cpu().numpy()

points = points.cpu().numpy()
labels = labels.cpu().numpy()

category_index = category.item()
category_name = category_names[category_index]

print("Object category:", category_name)

accuracy = np.mean(predictions == labels) * 100
print(f"Object point accuracy: {accuracy:.2f}%")


# -----------------------------
# VISUALIZATION
# -----------------------------

# Same color for the same part label in all views
colors = plt.cm.gist_ncar(np.linspace(0, 1, 50))

fig = plt.figure(figsize=(18, 6))

# Ground truth
ax1 = fig.add_subplot(131, projection="3d")

ax1.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c=colors[labels],
    s=5
)

ax1.set_title("Ground Truth Segmentation")
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")


# Prediction
ax2 = fig.add_subplot(132, projection="3d")

ax2.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c=colors[predictions],
    s=5
)

ax2.set_title("Predicted Segmentation")
ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.set_zlabel("Z")


# Prediction errors
ax3 = fig.add_subplot(133, projection="3d")

correct = predictions == labels

ax3.scatter(
    points[correct, 0],
    points[correct, 1],
    points[correct, 2],
    c="green",
    s=5,
    label="Correct"
)

ax3.scatter(
    points[~correct, 0],
    points[~correct, 1],
    points[~correct, 2],
    c="red",
    s=5,
    label="Incorrect"
)

ax3.set_title("Prediction Errors")
ax3.set_xlabel("X")
ax3.set_ylabel("Y")
ax3.set_zlabel("Z")
ax3.legend()


# Main title
fig.suptitle(
    f"PointNet ShapeNetPart Segmentation - {category_name}\n"
    f"Point Accuracy: {accuracy:.2f}%",
    fontsize=15
)

plt.tight_layout()

# Save image
output_path = os.path.join(
    OUTPUT_DIR,
    f"{category_name}_sample_{SAMPLE_INDEX}.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")

print("Visualization saved:", output_path)

plt.show()
plt.close()


import os
import torch
import matplotlib.pyplot as plt

from dataset import ShapeNetPartDataset
from pointnet_seg import PointNetPartSegmentation


# ---------------------------------
# Configuration
# ---------------------------------
ROOT = r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"
CHECKPOINT_PATH = "checkpoints/best_pointnet_seg.pth"
OUTPUT_DIR = "segmentation_visualizations"

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# ---------------------------------
# Load test dataset
# ---------------------------------
dataset = ShapeNetPartDataset(
    root=ROOT,
    split="test",
    num_points=1024,
    augment=False
)

category_names = list(dataset.category_to_index.keys())
category_index = dataset.category_to_index["Motorbike"]

# Find a Motorbike object
sample_index = None

for i in range(len(dataset)):
    points, category, labels = dataset[i]

    if category.item() == category_index:
        sample_index = i
        break

if sample_index is None:
    raise RuntimeError("No Motorbike object found in the test dataset.")

points, category, ground_truth = dataset[sample_index]

print("Selected object index:", sample_index)
print("Category: Motorbike")


# ---------------------------------
# Load PointNet model
# ---------------------------------
model = PointNetPartSegmentation(category_names).to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()


# ---------------------------------
# Make prediction
# ---------------------------------
with torch.no_grad():

    points_input = points.unsqueeze(0).to(device)
    category_input = category.unsqueeze(0).to(device)

    logits = model(points_input, category_input)

    prediction = logits.argmax(dim=2).squeeze(0).cpu()


# ---------------------------------
# Convert tensors to numpy
# ---------------------------------
points = points.numpy()
ground_truth = ground_truth.numpy()
prediction = prediction.numpy()


# ---------------------------------
# Calculate accuracy
# ---------------------------------
correct = prediction == ground_truth
errors = ~correct

accuracy = correct.sum() / len(ground_truth) * 100

print("\n========== MOTORBIKE RESULTS ==========")
print(f"Point-wise Accuracy: {accuracy:.2f}%")
print(f"Correct Points: {correct.sum()}/{len(ground_truth)}")
print(f"Incorrect Points: {errors.sum()}/{len(ground_truth)}")


# ---------------------------------
# Visualization
# ---------------------------------
fig = plt.figure(figsize=(18, 6))


# 1. Ground Truth
ax1 = fig.add_subplot(131, projection="3d")

ax1.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c=ground_truth % 20,
    cmap="tab20",
    s=5
)

ax1.set_title("Ground Truth")
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")


# 2. Prediction
ax2 = fig.add_subplot(132, projection="3d")

ax2.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c=prediction % 20,
    cmap="tab20",
    s=5
)

ax2.set_title("PointNet Prediction")
ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.set_zlabel("Z")


# 3. Segmentation Errors
ax3 = fig.add_subplot(133, projection="3d")

ax3.scatter(
    points[correct, 0],
    points[correct, 1],
    points[correct, 2],
    c="green",
    s=5,
    label="Correct"
)

ax3.scatter(
    points[errors, 0],
    points[errors, 1],
    points[errors, 2],
    c="red",
    s=5,
    label="Incorrect"
)

ax3.set_title("Segmentation Errors")
ax3.set_xlabel("X")
ax3.set_ylabel("Y")
ax3.set_zlabel("Z")
ax3.legend()


# ---------------------------------
# Display accuracy in figure title
# ---------------------------------
plt.suptitle(
    f"PointNet Part Segmentation - Motorbike | Accuracy: {accuracy:.2f}%",
    fontsize=16
)

plt.tight_layout()


# ---------------------------------
# Save figure
# ---------------------------------
output_path = os.path.join(
    OUTPUT_DIR,
    "motorbike_segmentation.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nVisualization saved to:", output_path)

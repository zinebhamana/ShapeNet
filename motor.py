
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm

from dataset import ShapeNetPartDataset
from pointnet_seg import PointNetPartSegmentation


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"

CHECKPOINT_PATH = "checkpoints/best_pointnet_seg.pth"

OUTPUT_DIR = "segmentation_visualizations"

TARGET_CATEGORY = "Motorbike"

NUM_POINTS = 1024

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# 2. MOTORBIKE PART LABELS
# ============================================================

# Labels observed in your dataset.
#
# The semantic names below are provisional.
# Verify their correspondence using dataset.py.

MOTORBIKE_PARTS = {
    30: "Body",
    31: "Handlebar",
    32: "Wheel",
    33: "Saddle",
    35: "Fuel Tank"
}

PART_COLORS = {
    30: "#0000FF",  # Body
    31: "#FFA500",  # Handlebar
    32: "#FF0000",  # Wheel
    33: "#008000",  # Saddle
    35: "#FFD700"   # Fuel Tank
}

VALID_LABELS = list(MOTORBIKE_PARTS.keys())

print("\n========== MOTORBIKE PART LABELS ==========")

for label, name in MOTORBIKE_PARTS.items():
    print(f"{name}: Label {label}")


# ============================================================
# 3. LOAD TEST DATASET
# ============================================================

dataset = ShapeNetPartDataset(
    root=ROOT,
    split="test",
    num_points=NUM_POINTS,
    augment=False
)

print("\nTest dataset loaded!")

print("Number of objects:", len(dataset))

category_names = list(dataset.category_to_index.keys())

print("Categories:", category_names)


# ============================================================
# 4. CHECK CATEGORY
# ============================================================

if TARGET_CATEGORY not in dataset.category_to_index:

    raise ValueError(
        f"{TARGET_CATEGORY} not found in dataset!"
    )

category_index = dataset.category_to_index[TARGET_CATEGORY]


# ============================================================
# 5. FIND MOTORBIKE SAMPLE
# ============================================================

sample_index = None

for i in range(len(dataset)):

    points, category, labels = dataset[i]

    if category.item() == category_index:

        sample_index = i

        break


if sample_index is None:

    raise RuntimeError("No Motorbike found!")


# ============================================================
# 6. LOAD MOTORBIKE
# ============================================================

points, category, ground_truth = dataset[sample_index]

points = points.float()
ground_truth = ground_truth.long()

print("\n========== SELECTED MOTORBIKE ==========")

print("Sample index:", sample_index)
print("Category:", TARGET_CATEGORY)
print("Points shape:", points.shape)

print(
    "Ground truth labels:",
    torch.unique(ground_truth).tolist()
)


# ============================================================
# 7. VERIFY LABELS
# ============================================================

unique_labels, label_counts = torch.unique(
    ground_truth,
    return_counts=True
)

print("\n========== GROUND TRUTH PART STATISTICS ==========")

for label, count in zip(
    unique_labels.tolist(),
    label_counts.tolist()
):

    if label not in MOTORBIKE_PARTS:

        raise ValueError(
            f"Unknown label {label}. "
            "Update MOTORBIKE_PARTS after checking dataset.py."
        )

    print(
        f"{MOTORBIKE_PARTS[label]}: {count} points"
    )


# ============================================================
# 8. LOAD TRAINED MODEL
# ============================================================

model = PointNetPartSegmentation(
    category_names
).to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(checkpoint)

model.eval()

print("\nPointNet model loaded successfully!")


# ============================================================
# 9. MODEL PREDICTION
# ============================================================

with torch.no_grad():

    points_input = points.unsqueeze(0).float().to(device)

    category_input = category.reshape(1).long().to(device)

    logits = model(
        points_input,
        category_input
    )

    print("\nLogits shape:", logits.shape)

    if logits.shape[1] != points.shape[0]:

        raise ValueError(
            "Model output point dimension does not match input!"
        )

    number_of_classes = logits.shape[-1]

    # Global output encoding
    if number_of_classes > max(VALID_LABELS):

        valid_logits = logits[:, :, VALID_LABELS]

        local_prediction = valid_logits.argmax(dim=2).squeeze(0)

        prediction = torch.tensor(
            VALID_LABELS,
            device=local_prediction.device
        )[local_prediction]

    # Compact output encoding: five classes
    elif number_of_classes == len(VALID_LABELS):

        local_prediction = logits.argmax(dim=2).squeeze(0)

        prediction = torch.tensor(
            VALID_LABELS,
            device=local_prediction.device
        )[local_prediction]

    else:

        raise ValueError(
            f"Incompatible model output: {number_of_classes} classes. "
            "Check the label encoding used during training."
        )

    prediction = prediction.cpu()


# ============================================================
# 10. CONVERT TO NUMPY
# ============================================================

points_np = points.cpu().numpy()

ground_truth_np = ground_truth.cpu().numpy()

prediction_np = prediction.numpy()


# ============================================================
# 11. CALCULATE ACCURACY
# ============================================================

correct = prediction_np == ground_truth_np

errors = ~correct

accuracy = np.mean(correct) * 100

print("\n========== MOTORBIKE SEGMENTATION RESULTS ==========")

print(f"Point-wise Accuracy: {accuracy:.2f}%")

print(
    f"Correct points: {correct.sum()}/{len(ground_truth_np)}"
)

print(
    f"Incorrect points: {errors.sum()}/{len(ground_truth_np)}"
)


# ============================================================
# 12. PART STATISTICS
# ============================================================

print("\n========== PART LABEL STATISTICS ==========")

for label, part_name in MOTORBIKE_PARTS.items():

    gt_count = np.sum(
        ground_truth_np == label
    )

    pred_count = np.sum(
        prediction_np == label
    )

    print(f"\nPart: {part_name}")

    print("Ground Truth:", gt_count)

    print("Prediction:", pred_count)


# ============================================================
# 13. CREATE COLOR MAP
# ============================================================

colors = [
    PART_COLORS[label]
    for label in VALID_LABELS
]

color_map = ListedColormap(colors)

norm = BoundaryNorm(
    np.arange(-0.5, len(VALID_LABELS) + 0.5, 1),
    color_map.N
)

# Convert global labels into color indices

label_to_index = {
    label: index
    for index, label in enumerate(VALID_LABELS)
}

ground_truth_colors = np.array([
    label_to_index[label]
    for label in ground_truth_np
])

prediction_colors = np.array([
    label_to_index[label]
    for label in prediction_np
])

legend_elements = [

    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label=part_name,
        markerfacecolor=PART_COLORS[label],
        markersize=8
    )

    for label, part_name in MOTORBIKE_PARTS.items()
]


# ============================================================
# 14. 3D VISUALIZATION
# ============================================================

fig = plt.figure(figsize=(23, 8))


# ------------------------------------------------------------
# A. GROUND TRUTH
# ------------------------------------------------------------

ax1 = fig.add_subplot(131, projection="3d")

ax1.scatter(
    points_np[:, 0],
    points_np[:, 1],
    points_np[:, 2],
    c=ground_truth_colors,
    cmap=color_map,
    norm=norm,
    s=7,
    depthshade=False
)

ax1.set_title(
    "Ground Truth Segmentation",
    fontsize=14,
    fontweight="bold"
)

ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")

ax1.legend(
    handles=legend_elements,
    title="Motorbike Parts",
    loc="upper left",
    fontsize=8
)


# ------------------------------------------------------------
# B. POINTNET PREDICTION
# ------------------------------------------------------------

ax2 = fig.add_subplot(132, projection="3d")

ax2.scatter(
    points_np[:, 0],
    points_np[:, 1],
    points_np[:, 2],
    c=prediction_colors,
    cmap=color_map,
    norm=norm,
    s=7,
    depthshade=False
)

ax2.set_title(
    "PointNet Prediction",
    fontsize=14,
    fontweight="bold"
)

ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.set_zlabel("Z")

ax2.legend(
    handles=legend_elements,
    title="Predicted Parts",
    loc="upper left",
    fontsize=8
)


# ------------------------------------------------------------
# C. SEGMENTATION ERRORS
# ------------------------------------------------------------

ax3 = fig.add_subplot(133, projection="3d")

ax3.scatter(
    points_np[correct, 0],
    points_np[correct, 1],
    points_np[correct, 2],
    c="green",
    s=7,
    label="Correct",
    depthshade=False
)

ax3.scatter(
    points_np[errors, 0],
    points_np[errors, 1],
    points_np[errors, 2],
    c="red",
    s=7,
    label="Incorrect",
    depthshade=False
)

ax3.set_title(
    "Segmentation Errors",
    fontsize=14,
    fontweight="bold"
)

ax3.set_xlabel("X")
ax3.set_ylabel("Y")
ax3.set_zlabel("Z")

ax3.legend()


# ============================================================
# 15. FINAL TITLE
# ============================================================

plt.suptitle(
    f"PointNet Motorbike Part Segmentation | "
    f"Accuracy: {accuracy:.2f}%",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.93]
)


# ============================================================
# 16. SAVE VISUALIZATION
# ============================================================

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


# ============================================================
# 17. SAVE PREDICTION DATA
# ============================================================

np.savez(
    os.path.join(
        OUTPUT_DIR,
        "motorbike_prediction.npz"
    ),
    points=points_np,
    ground_truth=ground_truth_np,
    prediction=prediction_np,
    correct=correct
)


# ============================================================
# 18. FINAL RESULTS
# ============================================================

print("\n============================================")

print("MOTORBIKE PREDICTION COMPLETED")

print("============================================")

print("Category:", TARGET_CATEGORY)

print(f"Accuracy: {accuracy:.2f}%")

print("Visualization saved at:")

print(output_path)

print("\nPrediction data saved successfully!")

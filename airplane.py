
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

TARGET_CATEGORY = "Airplane"

NUM_POINTS = 1024

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# 2. AIRPLANE PART LABELS
# ============================================================

# Standard GLOBAL ShapeNetPart labels
#
# Airplane:
# 0 = Body
# 1 = Wing
# 2 = Tail
# 3 = Engine

AIRPLANE_PARTS = {
    0: "Body",
    1: "Wing",
    2: "Tail",
    3: "Engine"
}

PART_COLORS = {
    0: "#0000FF",  # Body: Blue
    1: "#FFA500",  # Wing: Orange
    2: "#FF0000",  # Tail: Red
    3: "#008000"   # Engine: Green
}

print("\n========== AIRPLANE PART LABELS ==========")

for label_id, name in AIRPLANE_PARTS.items():
    print(f"Label {label_id}: {name}")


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
# 4. CHECK AIRPLANE CATEGORY
# ============================================================

if TARGET_CATEGORY not in dataset.category_to_index:

    raise ValueError(
        f"{TARGET_CATEGORY} not found in dataset!"
    )

category_index = dataset.category_to_index[TARGET_CATEGORY]


# ============================================================
# 5. FIND AN AIRPLANE SAMPLE
# ============================================================

sample_index = None

for i in range(len(dataset)):

    points, category, labels = dataset[i]

    if category.item() == category_index:

        sample_index = i

        break


if sample_index is None:

    raise RuntimeError(
        "No Airplane found in the test dataset!"
    )


# ============================================================
# 6. LOAD SELECTED AIRPLANE
# ============================================================

points, category, ground_truth = dataset[sample_index]

points = points.float()
ground_truth = ground_truth.long()

print("\n========== SELECTED AIRPLANE ==========")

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

print("\n========== GROUND TRUTH LABEL VERIFICATION ==========")

for label, count in zip(
    unique_labels.tolist(),
    label_counts.tolist()
):

    if label not in AIRPLANE_PARTS:

        raise ValueError(
            f"Unknown Airplane label: {label}. "
            "Check the label encoding in dataset.py."
        )

    print(
        f"{AIRPLANE_PARTS[label]} "
        f"(Label {label}): {count} points"
    )


# ============================================================
# 8. LOAD TRAINED POINTNET MODEL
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

    # Check output dimensions
    if logits.shape[1] != points.shape[0]:

        raise ValueError(
            "Model output point dimension does not match input!"
        )

    # Check output classes
    if logits.shape[-1] <= max(AIRPLANE_PARTS.keys()):

        raise ValueError(
            "Model does not output all required Airplane labels. "
            "Check pointnet_seg.py and your training label encoding."
        )

    # Restrict prediction to Airplane labels
    valid_labels = list(AIRPLANE_PARTS.keys())

    valid_logits = logits[:, :, valid_labels]

    # Convert local argmax positions to global label IDs
    prediction = valid_logits.argmax(dim=2).squeeze(0)

    prediction = torch.tensor(
        valid_labels,
        device=prediction.device
    )[prediction]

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

print("\n========== SEGMENTATION RESULTS ==========")

print(f"Point-wise Accuracy: {accuracy:.2f}%")

print(
    f"Correct points: "
    f"{correct.sum()}/{len(ground_truth_np)}"
)

print(
    f"Incorrect points: "
    f"{errors.sum()}/{len(ground_truth_np)}"
)


# ============================================================
# 12. PART LABEL STATISTICS
# ============================================================

print("\n========== PART LABEL STATISTICS ==========")

for label_id, part_name in AIRPLANE_PARTS.items():

    gt_count = np.sum(
        ground_truth_np == label_id
    )

    pred_count = np.sum(
        prediction_np == label_id
    )

    print(f"\n{part_name} (Label {label_id})")

    print("Ground Truth:", gt_count)

    print("Prediction:", pred_count)


# ============================================================
# 13. CREATE DISCRETE COLOR MAP
# ============================================================

colors = [
    PART_COLORS[i]
    for i in range(4)
]

color_map = ListedColormap(colors)

norm = BoundaryNorm(
    np.arange(-0.5, 4.5, 1),
    color_map.N
)

legend_elements = [

    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label=part_name,
        markerfacecolor=PART_COLORS[label_id],
        markersize=8
    )

    for label_id, part_name in AIRPLANE_PARTS.items()
]


# ============================================================
# 14. 3D VISUALIZATION
# ============================================================

fig = plt.figure(figsize=(22, 8))


# ------------------------------------------------------------
# A. GROUND TRUTH
# ------------------------------------------------------------

ax1 = fig.add_subplot(
    131,
    projection="3d"
)

ax1.scatter(
    points_np[:, 0],
    points_np[:, 1],
    points_np[:, 2],
    c=ground_truth_np,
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
    title="Airplane Parts",
    loc="upper left"
)


# ------------------------------------------------------------
# B. POINTNET PREDICTION
# ------------------------------------------------------------

ax2 = fig.add_subplot(
    132,
    projection="3d"
)

ax2.scatter(
    points_np[:, 0],
    points_np[:, 1],
    points_np[:, 2],
    c=prediction_np,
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
    loc="upper left"
)


# ------------------------------------------------------------
# C. SEGMENTATION ERRORS
# ------------------------------------------------------------

ax3 = fig.add_subplot(
    133,
    projection="3d"
)

# Correct points
ax3.scatter(
    points_np[correct, 0],
    points_np[correct, 1],
    points_np[correct, 2],
    c="#00AA00",
    s=7,
    label="Correct",
    depthshade=False
)

# Incorrect points
ax3.scatter(
    points_np[errors, 0],
    points_np[errors, 1],
    points_np[errors, 2],
    c="#FF0000",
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

ax3.legend(loc="upper left")


# ============================================================
# 15. FINAL TITLE
# ============================================================

plt.suptitle(
    f"PointNet Airplane Part Segmentation | "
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
    "airplane_segmentation.png"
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
        "airplane_prediction.npz"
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
print("PREDICTION COMPLETED")
print("============================================")

print(f"Category: {TARGET_CATEGORY}")

print(f"Accuracy: {accuracy:.2f}%")

print("Visualization saved at:")
print(output_path)

print("\nPrediction data saved successfully!")

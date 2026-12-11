
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from dataset import ShapeNetPartDataset
from pointnet_seg import PointNetPartSegmentation


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"

CHECKPOINT = "checkpoints/best_pointnet_seg.pth"

NUM_POINTS = 1024
BATCH_SIZE = 16
NUM_PARTS = 50

OUTPUT_DIR = "segmentation_visualizations"


# =====================================================
# 2. DEVICE
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# =====================================================
# 3. LOAD TEST DATASET
# =====================================================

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
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("TEST dataset loaded:", len(test_dataset), "objects")


# =====================================================
# 4. LOAD TRAINED MODEL
# =====================================================

category_names = list(test_dataset.category_to_index.keys())

model = PointNetPartSegmentation(category_names).to(device)

if not os.path.exists(CHECKPOINT):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT}"
    )

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully!")


# =====================================================
# 5. MAKE PREDICTIONS
# =====================================================

all_true = []
all_pred = []

print("\nCalculating predictions...")

with torch.no_grad():

    for batch_idx, (points, categories, labels) in enumerate(test_loader):

        points = points.to(device).float()
        categories = categories.to(device).long()
        labels = labels.to(device).long()

        # Dataset returns (B, N, 3).
        # The model transposes internally in forward().
        # DO NOT transpose points here.

        if batch_idx == 0:
            print("Input shape:", points.shape)

        logits = model(points, categories)

        if batch_idx == 0:
            print("Output shape:", logits.shape)

        # Predictions: (B, N)
        predictions = torch.argmax(logits, dim=2)

        all_true.append(labels.cpu().numpy().reshape(-1))
        all_pred.append(predictions.cpu().numpy().reshape(-1))

        if (batch_idx + 1) % 20 == 0:
            print(
                f"Processed {batch_idx + 1}/{len(test_loader)} batches"
            )


# =====================================================
# 6. CONCATENATE ALL PREDICTIONS
# =====================================================

all_true = np.concatenate(all_true)
all_pred = np.concatenate(all_pred)

print("\nTotal points:", len(all_true))


# =====================================================
# 7. CALCULATE CONFUSION MATRIX
# =====================================================

labels_range = np.arange(NUM_PARTS)

cm = confusion_matrix(
    all_true,
    all_pred,
    labels=labels_range
)

print("Confusion matrix shape:", cm.shape)


# =====================================================
# 8. CREATE OUTPUT DIRECTORY
# =====================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# 9. SAVE RAW CONFUSION MATRIX AS CSV
# =====================================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.csv"
)

df_cm = pd.DataFrame(
    cm,
    index=[f"True_{i}" for i in labels_range],
    columns=[f"Pred_{i}" for i in labels_range]
)

df_cm.to_csv(csv_path)

print("CSV saved:", csv_path)


# =====================================================
# 10. NORMALIZE CONFUSION MATRIX
# =====================================================

row_sums = cm.sum(axis=1, keepdims=True)

cm_normalized = np.divide(
    cm.astype(float),
    row_sums,
    out=np.zeros_like(cm, dtype=float),
    where=row_sums != 0
)


# =====================================================
# 11. PLOT NORMALIZED CONFUSION MATRIX
# =====================================================

plt.figure(figsize=(20, 17))

sns.heatmap(
    cm_normalized,
    cmap="Blues",
    vmin=0,
    vmax=1,
    square=True,
    xticklabels=labels_range,
    yticklabels=labels_range,
    cbar_kws={
        "label": "Normalized proportion"
    }
)

plt.title(
    "ShapeNetPart - PointNet Confusion Matrix",
    fontsize=17,
    pad=20
)

plt.xlabel(
    "Predicted Part Label",
    fontsize=13
)

plt.ylabel(
    "True Part Label",
    fontsize=13
)

plt.xticks(rotation=0)
plt.yticks(rotation=0)

plt.tight_layout()


# =====================================================
# 12. SAVE FIGURE
# =====================================================

image_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.png"
)

plt.savefig(
    image_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# =====================================================
# 13. FINAL RESULTS
# =====================================================

print("\n========================================")
print("CONFUSION MATRIX COMPLETED SUCCESSFULLY")
print("========================================")

print("Test objects:", len(test_dataset))
print("Total points:", len(all_true))
print("Matrix size:", cm.shape)

print("\nGenerated files:")
print(image_path)
print(csv_path)

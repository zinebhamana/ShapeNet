
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ShapeNetPartDataset
from pointnet_seg import PointNetPartSegmentation


# =========================
# CONFIGURATION
# =========================

NUM_POINTS = 1024
NUM_PARTS = 50
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# =========================
# DATASET
# =========================

train_dataset = ShapeNetPartDataset(
    split="train",
    num_points=NUM_POINTS,
    augment=True
)

val_dataset = ShapeNetPartDataset(
    split="val",
    num_points=NUM_POINTS,
    augment=False
)

category_names = list(train_dataset.category_to_index.keys())
NUM_CATEGORIES = len(category_names)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("Training objects:", len(train_dataset))
print("Validation objects:", len(val_dataset))
print("Number of categories:", NUM_CATEGORIES)


# =========================
# MODEL
# =========================

model = PointNetPartSegmentation(category_names).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    betas=(0.9, 0.999),
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=20,
    gamma=0.5
)

os.makedirs("checkpoints", exist_ok=True)


# =========================
# CSV FILE
# =========================

history_file = "training_history_shapenetpart.csv"

with open(history_file, mode="w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Epoch",
        "Train_Loss",
        "Train_Accuracy",
        "Validation_Loss",
        "Validation_Accuracy"
    ])


# =========================
# TRAINING
# =========================

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for points, categories, labels in train_loader:

        points = points.to(DEVICE, non_blocking=True)
        categories = categories.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(points, categories)

        loss = criterion(
            outputs.reshape(-1, NUM_PARTS),
            labels.reshape(-1)
        )

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * points.size(0)

        predictions = torch.argmax(outputs, dim=2)

        train_correct += (predictions == labels).sum().item()
        train_total += labels.numel()

    train_loss /= len(train_dataset)
    train_accuracy = train_correct / train_total


    # =========================
    # VALIDATION
    # =========================

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for points, categories, labels in val_loader:

            points = points.to(DEVICE, non_blocking=True)
            categories = categories.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(points, categories)

            loss = criterion(
                outputs.reshape(-1, NUM_PARTS),
                labels.reshape(-1)
            )

            val_loss += loss.item() * points.size(0)

            predictions = torch.argmax(outputs, dim=2)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.numel()

    val_loss /= len(val_dataset)
    val_accuracy = val_correct / val_total


    # =========================
    # LEARNING RATE
    # =========================

    scheduler.step()

    current_lr = optimizer.param_groups[0]["lr"]


    # =========================
    # PRINT RESULTS
    # =========================

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_accuracy * 100:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy * 100:.2f}%"
    )


    # =========================
    # SAVE CSV RESULTS
    # =========================

    with open(history_file, mode="a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            epoch + 1,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy
        ])


    # =========================
    # SAVE BEST MODEL
    # =========================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "category_names": category_names
            },
            "checkpoints/best_pointnet_seg.pth"
        )

        print("Best model saved!")


# =========================
# END
# =========================

print("\nTraining completed!")
print("Best validation loss:", best_val_loss)
print("CSV file:", history_file)
print("Best model: checkpoints/best_pointnet_seg.pth")

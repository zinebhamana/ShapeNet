
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ShapeNetPartDataset
from dgcnn import DGCNNPartSegmentation


ROOT = r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"

BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 0.001
NUM_POINTS = 1024
K = 20

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs("checkpoints", exist_ok=True)

print("Device:", DEVICE)

train_dataset = ShapeNetPartDataset(
    root=ROOT,
    split="train",
    num_points=NUM_POINTS,
    augment=True
)

val_dataset = ShapeNetPartDataset(
    root=ROOT,
    split="val",
    num_points=NUM_POINTS,
    augment=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

category_names = list(train_dataset.category_to_index.keys())

model = DGCNNPartSegmentation(
    category_names,
    k=K
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=20,
    gamma=0.5
)

best_val_loss = float("inf")

history_path = "training_history_dgcnn.csv"

with open(history_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Epoch",
        "Train_Loss",
        "Train_Accuracy",
        "Validation_Loss",
        "Validation_Accuracy"
    ])


for epoch in range(EPOCHS):

    # ---------------- TRAIN ----------------

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for points, categories, labels in train_loader:

        points = points.to(DEVICE).float()
        categories = categories.to(DEVICE).long()
        labels = labels.to(DEVICE).long()

        optimizer.zero_grad()

        outputs = model(points, categories)

        loss = criterion(
            outputs.reshape(-1, 50),
            labels.reshape(-1)
        )

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=2)

        train_correct += (predictions == labels).sum().item()
        train_total += labels.numel()

        train_loss += loss.item()

    train_loss /= len(train_loader)
    train_accuracy = 100 * train_correct / train_total

    # ---------------- VALIDATION ----------------

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for points, categories, labels in val_loader:

            points = points.to(DEVICE).float()
            categories = categories.to(DEVICE).long()
            labels = labels.to(DEVICE).long()

            outputs = model(points, categories)

            loss = criterion(
                outputs.reshape(-1, 50),
                labels.reshape(-1)
            )

            predictions = outputs.argmax(dim=2)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.numel()

            val_loss += loss.item()

    val_loss /= len(val_loader)
    val_accuracy = 100 * val_correct / val_total

    scheduler.step()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.2f}%"
    )

    with open(history_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch + 1,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy
        ])

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "category_names": category_names,
                "k": K,
                "epoch": epoch + 1,
                "val_loss": val_loss
            },
            "checkpoints/best_dgcnn.pth"
        )

        print("Best DGCNN model saved!")

print("\nDGCNN training completed!")
print("Best validation loss:", best_val_loss)

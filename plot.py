
import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================
# CONFIGURATION
# =========================

CSV_FILE = "training_history_shapenetpart.csv"
OUTPUT_DIR = "training_curves"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# LOAD CSV FILE
# =========================

data = pd.read_csv(CSV_FILE)

epochs = data["Epoch"]

train_loss = data["Train_Loss"]
val_loss = data["Validation_Loss"]

train_accuracy = data["Train_Accuracy"] * 100
val_accuracy = data["Validation_Accuracy"] * 100

# Find best epochs
best_loss_index = val_loss.idxmin()
best_loss_epoch = int(epochs[best_loss_index])
best_loss = val_loss[best_loss_index]

best_accuracy_index = val_accuracy.idxmax()
best_accuracy_epoch = int(epochs[best_accuracy_index])
best_accuracy = val_accuracy[best_accuracy_index]


# =========================
# LOSS CURVE
# =========================

plt.figure(figsize=(10, 6))

plt.plot(epochs, train_loss, label="Training Loss")
plt.plot(epochs, val_loss, label="Validation Loss")

# Mark best validation loss
plt.axvline(
    x=best_loss_epoch,
    color="red",
    linestyle="--",
    label=f"Best Model (Epoch {best_loss_epoch})"
)

plt.scatter(
    best_loss_epoch,
    best_loss,
    color="red",
    zorder=5
)

plt.annotate(
    f"Best Val Loss = {best_loss:.4f}\nEpoch {best_loss_epoch}",
    xy=(best_loss_epoch, best_loss),
    xytext=(best_loss_epoch - 12, best_loss + 0.12),
    arrowprops=dict(arrowstyle="->", color="red")
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ShapeNetPart - Training and Validation Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "loss_curve.png"),
    dpi=300
)

plt.show()
plt.close()


# =========================
# ACCURACY CURVE
# =========================

plt.figure(figsize=(10, 6))

plt.plot(epochs, train_accuracy, label="Training Accuracy")
plt.plot(epochs, val_accuracy, label="Validation Accuracy")

# Mark best validation accuracy
plt.axvline(
    x=best_accuracy_epoch,
    color="red",
    linestyle="--",
    label=f"Best Model (Epoch {best_accuracy_epoch})"
)

plt.scatter(
    best_accuracy_epoch,
    best_accuracy,
    color="red",
    zorder=5
)

plt.annotate(
    f"Best Val Accuracy = {best_accuracy:.2f}%\nEpoch {best_accuracy_epoch}",
    xy=(best_accuracy_epoch, best_accuracy),
    xytext=(best_accuracy_epoch - 15, best_accuracy - 5),
    arrowprops=dict(arrowstyle="->", color="red")
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("ShapeNetPart - Training and Validation Accuracy")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_curve.png"),
    dpi=300
)

plt.show()
plt.close()


# =========================
# END
# =========================

print("Training curves generated successfully!")

print(f"Best validation loss: {best_loss:.4f} at epoch {best_loss_epoch}")
print(f"Best validation accuracy: {best_accuracy:.2f}% at epoch {best_accuracy_epoch}")

print("Images saved in:", OUTPUT_DIR)

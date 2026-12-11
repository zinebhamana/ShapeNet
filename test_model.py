
import torch
from torch.utils.data import DataLoader

from dataset import ShapeNetPartDataset
from pointnet_seg import PointNetPartSegmentation


# Load a small training batch.
dataset = ShapeNetPartDataset(
    split="train",
    augment=True
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True
)

points, categories, labels = next(iter(loader))

# Create the model using the dataset's category order.
category_names = list(dataset.category_to_index.keys())

model = PointNetPartSegmentation(category_names)

# Forward pass.
model.train()

logits = model(points, categories)

print("\n========== MODEL TEST ==========")
print("Input points:", points.shape)
print("Input categories:", categories.shape)
print("Predicted logits:", logits.shape)

# Calculate segmentation loss.
loss = torch.nn.functional.cross_entropy(
    logits.reshape(-1, 50),
    labels.reshape(-1)
)

print("Segmentation loss:", loss.item())

# Check predictions.
predictions = logits.argmax(dim=2)

print("Predictions shape:", predictions.shape)
print("First object predicted parts:",
      predictions[0].unique().tolist())

print("\nModel test successful!")

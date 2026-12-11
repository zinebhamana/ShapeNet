
from torch.utils.data import DataLoader
from dataset import ShapeNetPartDataset, CATEGORY_PARTS

# Load the training split.
train_dataset = ShapeNetPartDataset(
    split="train",
    augment=True
)

# Load one batch.
loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)

points, categories, labels = next(iter(loader))

print("\n========== DATASET TEST ==========")
print("Points shape:", points.shape)
print("Categories shape:", categories.shape)
print("Labels shape:", labels.shape)

print("Point coordinates:", points[0, :5])
print("Category index:", categories[0].item())
print("Part labels:", labels[0].unique().tolist())

# Verify that every object's labels are valid for its category.
for i in range(len(labels)):
    category_index = categories[i].item()
    category_name = list(train_dataset.category_to_index.keys())[
        category_index
    ]

    valid_parts = CATEGORY_PARTS[category_name]
    actual_parts = set(labels[i].unique().tolist())

    assert actual_parts.issubset(set(valid_parts)), (
        f"Invalid labels for {category_name}: {actual_parts}"
    )

print("\nDataset test successful!")

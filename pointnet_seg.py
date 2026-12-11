
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointNetPartSegmentation(nn.Module):

    def __init__(self, category_names):
        super().__init__()

        self.num_categories = len(category_names)
        self.num_parts = 50

        # Point feature extraction.
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 64, 1)
        self.bn2 = nn.BatchNorm1d(64)

        self.conv3 = nn.Conv1d(64, 64, 1)
        self.bn3 = nn.BatchNorm1d(64)

        self.conv4 = nn.Conv1d(64, 128, 1)
        self.bn4 = nn.BatchNorm1d(128)

        self.conv5 = nn.Conv1d(128, 1024, 1)
        self.bn5 = nn.BatchNorm1d(1024)

        # Combine local features, global features,
        # and the one-hot object category.
        combined_channels = 64 + 1024 + self.num_categories

        self.conv6 = nn.Conv1d(combined_channels, 512, 1)
        self.bn6 = nn.BatchNorm1d(512)

        self.conv7 = nn.Conv1d(512, 256, 1)
        self.bn7 = nn.BatchNorm1d(256)

        self.conv8 = nn.Conv1d(256, 128, 1)
        self.bn8 = nn.BatchNorm1d(128)

        self.dropout = nn.Dropout(0.3)

        self.conv9 = nn.Conv1d(128, self.num_parts, 1)

    def forward(self, points, categories):

        # Input: (B, N, 3)
        x = points.transpose(1, 2)

        # Local point features.
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        local_features = F.relu(self.bn3(self.conv3(x)))

        # Global feature.
        x = F.relu(self.bn4(self.conv4(local_features)))
        x = F.relu(self.bn5(self.conv5(x)))

        global_features = torch.max(
            x, dim=2, keepdim=True
        )[0]

        batch_size = points.size(0)
        num_points = points.size(1)

        # One-hot category information.
        category_one_hot = F.one_hot(
            categories,
            num_classes=self.num_categories
        ).float()

        category_features = category_one_hot.unsqueeze(2)

        category_features = category_features.expand(
            -1, -1, num_points
        )

        # Repeat global features for every point.
        global_features = global_features.expand(
            -1, -1, num_points
        )

        # Combine features.
        features = torch.cat(
            [
                local_features,
                global_features,
                category_features
            ],
            dim=1
        )

        x = F.relu(self.bn6(self.conv6(features)))
        x = F.relu(self.bn7(self.conv7(x)))

        x = self.dropout(x)

        x = F.relu(self.bn8(self.conv8(x)))

        # Part classification.
        logits = self.conv9(x)

        # Output: (B, N, 50)
        logits = logits.transpose(1, 2)

        return logits

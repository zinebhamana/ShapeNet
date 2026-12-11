
import torch
import torch.nn as nn
import torch.nn.functional as F


def knn(x, k=20):
    """
    x: (B, C, N)
    Returns nearest-neighbor indices: (B, N, k)
    """
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx.transpose(2, 1) - inner - xx

    k = min(k, x.size(2))
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


def get_graph_feature(x, k=20):
    """
    x: (B, C, N)
    Returns edge features: (B, 2*C, N, k)
    """
    batch_size, num_dims, num_points = x.size()

    idx = knn(x, k=k)

    device = x.device
    idx_base = torch.arange(
        batch_size, device=device
    ).view(-1, 1, 1) * num_points

    idx = (idx + idx_base).reshape(-1)

    x = x.transpose(2, 1).contiguous()

    neighbors = x.reshape(
        batch_size * num_points, num_dims
    )[idx, :]

    neighbors = neighbors.view(
        batch_size, num_points, k, num_dims
    )

    central = x.view(
        batch_size, num_points, 1, num_dims
    ).expand(-1, -1, k, -1)

    edge_feature = torch.cat(
        [central, neighbors - central],
        dim=3
    )

    return edge_feature.permute(0, 3, 1, 2).contiguous()


class EdgeConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, x, k=20):

        edge_features = get_graph_feature(x, k=k)

        x = self.conv(edge_features)

        x = x.max(dim=-1)[0]

        return x


class DGCNNPartSegmentation(nn.Module):

    def __init__(self, category_names, k=20):
        super().__init__()

        self.num_categories = len(category_names)
        self.num_parts = 50
        self.k = k

        # Dynamic EdgeConv layers
        self.edge1 = EdgeConv(3 * 2, 64)
        self.edge2 = EdgeConv(64 * 2, 64)
        self.edge3 = EdgeConv(64 * 2, 128)
        self.edge4 = EdgeConv(128 * 2, 256)

        # Local feature channels: 64 + 64 + 128 + 256 = 512
        self.global_conv = nn.Sequential(
            nn.Conv1d(512, 1024, 1, bias=False),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )

        combined_channels = 512 + 1024 + self.num_categories

        self.segmentation_head = nn.Sequential(
            nn.Conv1d(combined_channels, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Conv1d(512, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Conv1d(256, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, self.num_parts, 1)
        )

    def forward(self, points, categories):
        """
        points: (B, N, 3)
        categories: (B,)
        output: (B, N, 50)
        """

        if points.shape[-1] == 3:
            x = points.transpose(1, 2).contiguous()
        elif points.shape[1] == 3:
            x = points.contiguous()
        else:
            raise ValueError(
                f"Unexpected input shape: {points.shape}"
            )

        # Dynamic graph feature extraction
        x1 = self.edge1(x, self.k)
        x2 = self.edge2(x1, self.k)
        x3 = self.edge3(x2, self.k)
        x4 = self.edge4(x3, self.k)

        # Local features
        local_features = torch.cat(
            [x1, x2, x3, x4],
            dim=1
        )

        # Global features
        global_features = self.global_conv(local_features)

        global_features = torch.max(
            global_features,
            dim=2,
            keepdim=True
        )[0]

        num_points = x.size(2)

        global_features = global_features.expand(
            -1, -1, num_points
        )

        # Category one-hot encoding
        category_features = F.one_hot(
            categories,
            num_classes=self.num_categories
        ).float()

        category_features = category_features.unsqueeze(2).expand(
            -1, -1, num_points
        )

        # Combine local, global and category features
        features = torch.cat(
            [
                local_features,
                global_features,
                category_features
            ],
            dim=1
        )

        logits = self.segmentation_head(features)

        return logits.transpose(1, 2).contiguous()

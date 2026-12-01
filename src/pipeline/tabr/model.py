import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

    def forward(self, x):
        return self.network(x)


class TabR(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes,
        hidden_dim=128
    ):
        super().__init__()

        self.encoder = Encoder(input_dim, hidden_dim)

        self.query_projection = nn.Linear(
            hidden_dim, hidden_dim, bias=False
        )

        self.key_projection = nn.Linear(
            hidden_dim, hidden_dim, bias=False
        )

        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_classes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),

            nn.Linear(hidden_dim, num_classes)
        )

        self.num_classes = num_classes

    def encode(self, x):
        return self.encoder(x)

    def forward(
        self,
        x,
        retrieved_embeddings,
        retrieved_labels,
        similarities
    ):
        query = self.encoder(x)

        query = self.query_projection(query)

        query = F.normalize(query, dim=-1)

        keys = self.key_projection(retrieved_embeddings)

        keys = F.normalize(keys, dim=-1)

        scores = (
            query.unsqueeze(1) * keys
        ).sum(dim=-1)

        scores = scores + similarities

        weights = torch.softmax(scores, dim=1)

        retrieved_context = torch.sum(
            weights.unsqueeze(-1) * retrieved_embeddings,
            dim=1
        )

        retrieved_label_context = torch.sum(
            weights.unsqueeze(-1) * retrieved_labels,
            dim=1
        )

        combined = torch.cat(
            [
                query,
                retrieved_context,
                retrieved_label_context
            ],
            dim=-1
        )

        return self.predictor(combined)


import faiss
import numpy as np
import torch


class RetrievalIndex:

    def __init__(self, k=32):
        self.k = k
        self.index = None
        self.embeddings = None
        self.labels = None

    def build(self, embeddings, labels):

        embeddings = np.asarray(
            embeddings, dtype=np.float32
        )

        self.embeddings = embeddings
        self.labels = np.asarray(labels, dtype=np.int64)

        dimension = embeddings.shape[1]

        # Cosine similarity through normalized vectors
        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

    def search(self, queries, device):

        queries = np.asarray(
            queries, dtype=np.float32
        )

        distances, indices = self.index.search(
            queries, self.k
        )

        valid = indices >= 0

        safe_indices = np.maximum(indices, 0)

        retrieved_embeddings = self.embeddings[
            safe_indices
        ]

        retrieved_labels = self.labels[
            safe_indices
        ]

        embeddings = torch.tensor(
            retrieved_embeddings,
            dtype=torch.float32,
            device=device
        )

        labels = torch.tensor(
            retrieved_labels,
            dtype=torch.long,
            device=device
        )

        similarities = torch.tensor(
            distances,
            dtype=torch.float32,
            device=device
        )

        mask = torch.tensor(
            valid,
            dtype=torch.bool,
            device=device
        )

        return embeddings, labels, similarities, mask


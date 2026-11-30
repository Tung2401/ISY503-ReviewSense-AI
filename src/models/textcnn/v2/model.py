"""Multi-kernel TextCNN, inspired by Kim (2014), with random embeddings and embedding dropout."""
import torch
from torch import nn


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, kernel_sizes, filters, dropout, embedding_dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(embedding_dropout)
        self.kernel_sizes = tuple(kernel_sizes)
        self.convs = nn.ModuleList(
            nn.Conv1d(embedding_dim, filters, kernel_size=k)
            for k in self.kernel_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(filters * len(self.kernel_sizes), 1)

    def forward(self, ids):
        # ids: [batch, sequence]; embedded: [batch, channels, sequence].
        lengths = ids.ne(0).sum(dim=1).clamp_min(1)
        embedded = self.embedding_dropout(self.embedding(ids)).transpose(1, 2)
        pooled = []
        for k, conv in zip(self.kernel_sizes, self.convs):
            features = torch.relu(conv(embedded))
            # Exclude padding-only and incomplete windows for normal reviews.
            # For reviews shorter than k, retain one partially padded window.
            valid = (lengths - k + 1).clamp_min(1)
            positions = torch.arange(features.size(2), device=ids.device)
            features = features.masked_fill(
                positions[None, None, :] >= valid[:, None, None],
                torch.finfo(features.dtype).min,
            )
            pooled.append(features.amax(dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1))).squeeze(1)

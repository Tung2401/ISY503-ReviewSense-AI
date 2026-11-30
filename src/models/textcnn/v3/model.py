"""V3: regularised multi-kernel TextCNN with masked max and mean pooling."""
import torch
from torch import nn

 
def masked_pool(features, valid):
    """Pool only valid convolution windows; valid is at least one per row."""
    positions = torch.arange(features.size(2), device=features.device)
    mask = positions[None, None, :] < valid[:, None, None]
    maximum = features.masked_fill(~mask, torch.finfo(features.dtype).min).amax(dim=2)
    mean = features.masked_fill(~mask, 0).sum(dim=2) / valid[:, None]
    return maximum, mean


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
        self.classifier = nn.Linear(2 * filters * len(self.kernel_sizes), 1)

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
            maximum, mean = masked_pool(features, valid)
            pooled.extend((maximum, mean))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1))).squeeze(1)

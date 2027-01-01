import torch
import torch.nn.functional as F


def encode_plots(model, pixels, grids):
    images, _ = model.get_image_features(pixels, grids)
    if len(images) != len(grids) or any(x.ndim != 2 for x in images):
        raise ValueError("Expected one sequence of projected patches per plot")
    return F.normalize(torch.stack([x.float().mean(0) for x in images]), dim=-1)


def encode_text(model, ids, mask):
    weights = mask.unsqueeze(-1).float()
    vectors = model.get_input_embeddings()(ids).float()
    return F.normalize((vectors * weights).sum(1) / weights.sum(1).clamp_min(1), dim=-1)


def contrastive_terms(plots, captions, labels, temperature):
    n = len(labels)
    if temperature <= 0 or plots.shape != captions.shape or len(plots) != n:
        raise ValueError("Expected matched plot, caption and type rows and positive temperature")
    if n < 2:
        zero = (plots.sum() + captions.sum()) * 0
        return zero, zero
    targets = torch.arange(n, device=plots.device)
    aligned = (plots @ captions.T) / temperature
    cross = (F.cross_entropy(aligned, targets) + F.cross_entropy(aligned.T, targets)) / 2
    diagonal = torch.eye(n, dtype=torch.bool, device=plots.device)
    positive = (labels[:, None] == labels[None, :]) & ~diagonal
    logits = (plots @ plots.T) / temperature
    log_probs = F.log_softmax(logits.masked_fill(diagonal, -torch.inf), dim=1)
    count = positive.sum(1)
    per_anchor = -log_probs.masked_fill(~positive, 0).sum(1) / count.clamp_min(1)
    intra = per_anchor.sum() / (count > 0).sum().clamp_min(1)
    return intra, cross

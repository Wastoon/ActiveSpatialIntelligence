import torch


def hierarchical_sid_metrics(sid_tokens, codebook_size):
    """Layer-wise usage and prefix collision metrics for [B,T,S,L] SID."""
    if sid_tokens.dim() != 4:
        raise ValueError(f"sid_tokens must be [B,T,S,L], got {tuple(sid_tokens.shape)}")
    b, t, s, layers = sid_tokens.shape
    out = {}
    for layer in range(layers):
        values = sid_tokens[..., layer]
        out[f"layer_{layer}_unique"] = float(torch.unique(values).numel())
        out[f"layer_{layer}_usage_fraction"] = float(torch.unique(values).numel()) / max(1, codebook_size)
        if t > 1:
            out[f"layer_{layer}_change_rate"] = (values[:, 1:] != values[:, :-1]).float().mean().item()
    for k in range(1, layers + 1):
        prefix = sid_tokens[..., :k].reshape(b, t, s, -1)
        if t > 1:
            out[f"prefix_{k}_stability"] = (prefix[:, 1:] == prefix[:, :-1]).all(dim=-1).float().mean().item()
        collisions = []
        for bt in prefix.reshape(-1, s, k):
            _, counts = torch.unique(bt, dim=0, return_counts=True)
            collisions.append((counts[counts > 1].sum() / max(1, s)).float())
        out[f"prefix_{k}_collision_rate"] = torch.stack(collisions).mean().item() if collisions else 0.0
    return out


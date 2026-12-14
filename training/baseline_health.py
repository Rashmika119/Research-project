"""Read-only baseline health diagnostics; do not modify model/RNG state."""
import torch
from models.scorer import ComplExScorer

class BaselineCollapsed(RuntimeError):
    pass

def activation_stats(z):
    return {'pre_relu_min': float(z.min()), 'pre_relu_max': float(z.max()),
            'relu_zero_fraction': float((z <= 0).float().mean())}

def representation_stats(e, r, inputs, positives, negatives):
    def scores(t):
        t = t.reshape(-1, 3).to(e.device)
        return ComplExScorer.score_vectors(e[t[:, 0]], r[t[:, 1]], e[t[:, 2]])
    pos, neg = scores(positives), scores(negatives)
    return {'entity_max_difference': float((e-e[:1]).abs().max()),
            'entity_mean_coordinate_std': float(e.std(dim=0, unbiased=False).mean()),
            'input_entity_norm': float(inputs.norm()), 'relation_norm': float(r.norm()),
            'positive_score_mean': float(pos.mean()), 'negative_score_mean': float(neg.mean()),
            'positive_score_std': float(pos.std(unbiased=False)),
            'negative_score_std': float(neg.std(unbiased=False))}

def is_collapsed(health):
    return health['relu_zero_fraction'] == 1. or health['entity_max_difference'] == 0.

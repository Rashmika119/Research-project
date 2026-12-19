"""Only E0 and E2 can be constructed on main."""
from training.model_factory import build_model

E2 = 'e2-residual-refinement'
ALL_ARCHITECTURES = (E2,)
MODEL_CONFIG = {'encoder_type':'rgat','scorer_type':'complex','dim':32,
                'num_layers':2,'heads':1,'dropout':0.2,'num_bases':None}


def independent_text(variant):
    return variant == E2


def warmup_epochs(variant, total_epochs, requested):
    if requested != 0 or total_epochs < 1 or variant not in ('baseline', E2):
        raise ValueError('Expected E0 or E2 without warmup')
    return 0


def configuration_id(architecture, warmup):
    warmup_epochs(architecture, 1, warmup)
    return architecture


def build_scratch_model(variant, num_entities, num_relations, model_config=None,
                        lm_name='roberta-base', lm_revision=None):
    settings = dict(model_config or MODEL_CONFIG)
    if variant == 'baseline':
        return build_model(settings, num_entities, num_relations)
    if variant != E2 or settings.pop('encoder_type') != 'rgat':
        raise ValueError('Expected E2 with RGAT')
    from models.shared_rgat import SharedStructuralRGAT, SharedRGATRefinement
    structural = SharedStructuralRGAT(num_entities, num_relations, arrangement='c', **settings)
    return SharedRGATRefinement(structural, lm_name=lm_name, lm_revision=lm_revision)

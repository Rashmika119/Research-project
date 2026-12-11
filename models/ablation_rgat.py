"""Controlled E1-E5 variants; one shared encoder, identical relation-text treatment."""
import torch
from torch import nn
from models.shared_rgat import SharedStructuralRGAT, SharedRGATRefinement


class AblationRGAT(SharedRGATRefinement):
    def __init__(self, variant, num_entities, num_relations, settings, lm_name, lm_revision):
        args = dict(settings)
        args.pop('encoder_type')
        structural = SharedStructuralRGAT(num_entities, num_relations, arrangement='c', **args)
        super().__init__(structural, refinement_gated=True, lm_name=lm_name, lm_revision=lm_revision)
        self.variant = variant
        self.soft_prompt = variant == "e1-soft-prompt"
        self.refinement_gated = variant == "e5-gated-refinement"
        if variant != 'e5-gated-refinement':
            for name in ('entity_text_gate', 'relation_text_gate', 'refinement_gate'):
                delattr(self, name)
        if variant == 'e1-soft-prompt':
            self.bridge.kg_to_lm = nn.Linear(settings['dim'], self.bridge.lm.hidden_size)

    def project_text(self, vectors, tokens, pooled, batch_size):
        parts = []
        for start in range(0, len(vectors), batch_size):
            stop = start + batch_size
            if self.variant != 'e1-soft-prompt':
                parts.append(self.bridge(pooled=pooled[start:stop].to(vectors.device)) if pooled is not None
                             else self.bridge(tokens['input_ids'][start:stop], tokens['attention_mask'][start:stop]))
                continue
            if pooled is not None:
                raise ValueError('Graph-conditioned text must never use a static pooled cache')
            lm = self.bridge.lm.lm
            ids, mask = tokens['input_ids'][start:stop], tokens['attention_mask'][start:stop]
            prompt = self.bridge.kg_to_lm(vectors[start:stop]).unsqueeze(1)
            inputs = torch.cat((prompt, lm.get_input_embeddings()(ids)), dim=1)
            extended = torch.cat((torch.ones_like(mask[:, :1]), mask), dim=1)
            # Frozen parameters, but NO no_grad/detach: learn prompts through the LM.
            hidden = lm(inputs_embeds=inputs, attention_mask=extended, return_dict=True).last_hidden_state[:, 1:]
            weights = mask.unsqueeze(-1).to(hidden.dtype)
            pooled_live = (hidden * weights).sum(1) / weights.sum(1)
            parts.append(self.bridge.lm_to_kg(pooled_live))
        return torch.cat(parts)

    def forward(self, edge_index, edge_type, entity_ids, relation_ids,
                entity_tokens, relation_tokens, refinement_edge_index,
                text_batch_size=None, entity_pooled=None, relation_pooled=None):
        h = self.structural.encode(edge_index, edge_type)[entity_ids]
        r = self.structural.scorer.relation_emb(relation_ids)
        batch = text_batch_size or len(h)
        te = self.project_text(h, entity_tokens, entity_pooled, batch)
        tr = self.project_text(r, relation_tokens, relation_pooled, batch)
        gated = self.variant == 'e5-gated-refinement'
        u = te if self.variant == "e1-soft-prompt" else h + (self.entity_text_gate.tanh() if gated else 1.) * te
        final_r = r + (self.relation_text_gate.tanh() if gated else 1.) * tr
        v = self.structural.refine(u, refinement_edge_index, edge_type)
        if self.variant in ('e1-soft-prompt', 'e2-independent-text'):
            return v, final_r
        return u + (self.refinement_gate.tanh() if gated else 1.) * v, final_r

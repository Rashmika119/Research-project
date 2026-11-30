# Two-model full-dataset protocol

Protocol: `full_fb15k_baseline_shared_c_300_adagrad_l2_warm30_v4`.
Only `baseline_seed0` and `shared-c-gated_seed0` are launched.
Settings: `comparison_config.yaml`.

## Architecture

L1 means RGATConv followed by ReLU and dropout(.2). L2 means RGATConv with
no added activation. Both models have two unique graph layers, one head, width64.

```text
BASELINE — KGOnlyBaselineRGAT

Random trainable entity embeddings E0
                  ↓
             L1 → L2
                  ↓
       Structural entities H
                  ↓
               ComplEx ← Trainable relation embeddings R0
                  ↓
        Triple scores → BCE loss
```

```text
SHARED C GATED — SharedStructuralRGAT + SharedRGATRefinement

Random trainable entity embeddings E0
                  ↓
             L1 → L2
                  ↓
       Structural entities H
                  ↓
    Text fusion U = H + tanh(gE) × TE
                  │
                  ├────────────────────────┐
                  ↓                        │
           SAME L1 → SAME L2                │
                  ↓                        │
           Refinement output V             │
                  ↓                        │
             tanh(gF) × V                  │
                  ↓                        │
                 ADD ←─────────────────────┘
                  ↓
      Efinal = U + tanh(gF) × V
                  ↓
               ComplEx ← Rfinal = R0 + tanh(gR) × TR
                  ↓
        Triple scores → BCE loss

Entity / relation descriptions
                  ↓
      Same frozen pretrained RoBERTa
                  ↓
      Cached masked-mean pooling (768)
                  ↓
      Same trainable projection module:
      Linear(768,64) → LayerNorm → GELU → Dropout(.1)
                  ↓
                TE / TR
```

Sharing means identical parameter objects, not copies initialized equally.
Integrated updates backpropagate through both uses of L1/L2. Each call draws
a fresh dropout mask. The skip preserves U while the refinement gate learns how
much V to add. Raw gates start at.01; initial coefficients are tanh(.01), not1.
There is no second text fusion after refinement and no soft prompt.

## Equations

Let G contain training edges plus inverses, and
`F_theta(X,G)=L2(dropout(ReLU(L1(X,G))),G)`.

```text
Baseline:
  H = F_theta(E0,G)
  Efinal = H; Rfinal = R0

Shared C gated:
  P(text) = sum_j mask_j × RoBERTa(text)_j / sum_j mask_j
  Q(p) = Dropout(GELU(LayerNorm(Wp+b)))
  TE = Q(P(entity descriptions)); TR = Q(P(relation descriptions))
  H = F_theta(E0,G)
  U = H + tanh(gE) × TE
  V = F_theta(U,G)                 # SAME theta
  Efinal = U + tanh(gF) × V
  Rfinal = R0 + tanh(gR) × TR
```

Pooling includes all unmasked tokens, including special tokens. Cache only frozen
pooled vectors; Q runs with gradients each update. Entity/relation text shares
the LM and projection. Each real64 embedding splits into real/imaginary halves
(complex width32). Both score triples using
`Re(sum_k e_h[k] × r[k] × conjugate(e_t[k]))`.
Loss is `mean(softplus(-positive_scores)) + mean(softplus(negative_scores))`.
Four negatives per positive are filtered against training facts only. Evaluation
filters facts from all splits. Average exact-tie rank is `1+higher+(equal-1)/2`.

## Training and evaluation

Full FB15K:14951 entities,1345 relations,483142/50000/59071 train/valid/test
triples. Training graph:966284 directed edges,2690 message relation types.
Preserve original mappings/splits and all candidates, including isolated entities.
No subset or synthetic research fallback.

| Setting | Baseline | Shared C gated |
|---|---|---|
| Seed | 0 | 0 |
| Epochs | 300 structural | 30 warmup + 270 integrated |
| Updates | 30300 baseline | 3030 warmup + 27270 integrated |
| First eligible validation | 5 | 35 |
| LM/projection/gates | None | Frozen LM, live projection,3 learned gates |
| Unique RGAT layers | 2 | 2 |
| Layer calls per main encoding | 2 | 4 |

Batch4831,101 updates/epoch,last42. AdaGrad lr0.5,weight decay0,embedding L2=.01,clip1,
ten negatives,float32,strict determinism. No scheduler/scaler,early stopping,
activation checkpointing; scoring uses micro4831 and accumulation1. Text batch256,length64; eval512/every5.
Encode the full graph anew for each update; share encoding across positive and
negative scores. Equal updates do not imply equal compute.

Shared C initializes every module before warmup. Warmup bypasses text/refinement
and trains only the structural path with ComplEx. At epoch11 the same model and
AdaGrad continue. Never load baseline weights. Structural fingerprints must match
at scratch initialization, but weights train independently thereafter.

Warmup validation5/10/15/20/25/30 and integrated-boundary diagnostic30 cannot select Shared C
checkpoints. Earliest equal best scheduled validation MRR wins. Test only the
selected checkpoint; model selection uses validation, never test. Baseline has
more eligible validation checks; this follows the approved schedules.

## Outputs and interpretation

Each child saves config/environment identity, dataset fingerprints,last.pt,best.pt,
history.csv,metrics.csv,results.json. Parent reports include comparison/runs/epochs/
steps/evaluations tables, paired differences, summary/training-behavior JSON,
research analysis, and15 PNG/PDF plots. Gate and warmup-transition plots show only
Shared C; baseline has neither. Each epoch streams progress and diagnostics.

This compares complete models. Text,gating,refinement,warmup and compute differ;
a gain cannot be attributed solely to sharing. Seed0 supports no significance or
across-seed consistency claim. Across-seed SD is null. Synthetic test fixtures
are not research measurements. CPU checks do not replace actual GPU experiments.

## Current root YAML workflow

comparison_config.yaml controls both independent FB15K runs: 300 epochs, width64,
10 negatives, batch4831, micro4831, accumulation1, validation every5. Shared C
uses30 warmup+270 integrated epochs; baseline has no warmup. Both use seed0.
101 updates/epoch,30300 per run,60600 total. Runtime disables native JIT before torch
imports. Change YAML and run.tag, push main and rerun the same notebook in a fresh
session. Child commands receive the same --config path. Changed settings start fresh.

Text resources remain the existing Freebase-ID-keyed resources. Alignment uses
full FB15K mappings; coverage.json and console output report missing entity text
and relation ID-word fallbacks. This does not claim complete FB15K descriptions.
Actual RoBERTa weights and GPU memory capacity still need Colab verification.

## Matched AdaGrad objective

Both models now use batch4831,micro4831,accumulation1,AdaGrad lr0.5,weight_decay0.
Loss is mean logistic over all positives and negatives plus .01 times squared
norms of the trainable input entity and relation tables. In Shared C these tables
belong to model.structural. Apply L2 once/update during both warmup and integrated
training; do not apply it to RGAT weights, text projection, gates or frozen RoBERTa.
101 updates/epoch;30300/model;60600/study. Final batch42. Shared C has3030 warmup
and27270 integrated updates. All other research settings remain unchanged.
Use a fresh run tag; previous Adam checkpoints cannot resume this experiment.

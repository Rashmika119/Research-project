# Controlled FB15k-237 experiments

Each branch loads experiment_config.yaml and runs notebooks/experiment.ipynb.
The notebook fetches its own branch and records the exact resolved SHA. Use the
recorded SHA in REPO_REF when resuming after a branch changes. New settings or
source require a fresh run tag. All trainable weights start from scratch; no
baseline checkpoint transfer. Actual frozen pretrained RoBERTa is mandatory.

## E4, E5 and E6 validation-only settings

Full FB15k-237:14541 entities,237 relations,272115/17535/20466 splits;
544230 train-plus-inverse edges,474 message relation types. Packed real width32
means16 complex coordinates. Seed0,100 epochs,10 negatives,AdaGrad lr 0.01,
mean logistic over all positive/negative examples without embedding L2. Optimizer weight_decay0,clip1,float32,
strict determinism,native JIT disabled. No scheduler or early stopping.
Batch4831,micro4831,accumulation1:57 updates/epoch,last1579,5700 total.
Validate and save last.pt every five epochs; select best.pt by validation MRR. No test scoring; eval batch512. Text batch256,length64,
frozen RoBERTa masked-mean pooling,trainable768-to32 projection with dropout.1.
RGAT:2 layers,1 head,dropout.2; ReLU/dropout after L1 only.

## Architectures

G is the SAME two-layer RGAT in both executions. H=G(E0).
Text projections TE,TR use the same trainable projection within each model.
E0: Efinal=H,Rfinal=R0; no text or refinement; no warmup.
E1: one trainable linear32-to768 projected prompt token from H (entities) or R0
(relations), prepended to each description. RoBERTa weights frozen/eval; gradients
flow through its operations to the prompt and graph. Pool original unmasked text
positions (including special tokens), excluding prompt/padding. U=TE (no direct structural-text fusion);
Efinal=G(U),Rfinal=R0+TR. No residual, gates or warmup; no static text cache.
E2: independent cached text; U=H+TE; Efinal=G(U),Rfinal=R0+TR; no warmup/gates.
E3: same as E2 but Efinal=U+G(U); no warmup/gates.
E4: same as E3;10 structural warmup+90 integrated epochs, same AdaGrad state.
E5:10 warmup+90 integrated; U=H+tanh(gE)*TE; Efinal=U+tanh(gF)*G(U);
Rfinal=R0+tanh(gR)*TR. Raw scalar gates initialized.01.
E6 uses the E5 equations from epoch 1 with zero warmup. Compare E5/E6 for warmup and E3/E6 for gating.

E1 restores the original entity path: prompted projected text goes directly into
shared graph refinement. E1 versus E2 changes BOTH prompting and additive fusion;
it cannot isolate the effect of soft prompts. The relation branch remains R0+TR. All text models include
relation text before gates are introduced. E2/E3 isolate residual addition;
E3/E4 isolate warmup; E4/E5 introduce all three gates together (not individually).
First eligible checkpoint epoch5 for E0-E3 and E6;15 for E4/E5. Warmup and boundary
metrics are diagnostics. No test queries are scored in these runs.

## Compute and evidence

Same full-graph encoding per optimizer update as main. No larger-batch proposal,
neighbor sampling, checkpointing or mixed precision was introduced. Main's existing
independent frozen feature cache is retained for E2-E6. Encoder executions:
E0=5700;E1/E2/E3/E6=11400;E4/E5=10830. E4/E5 updates:570 warmup+5130 integrated.
Sharing weights does not remove the second pass's compute or activations.
E1 stores differentiable LM activations across text batches and may exceed GPU
capacity. OOM must be reported, never silently change its architecture or budget.
One seed cannot establish statistical significance. No new research results are
claimed. Offline mocked/derivative checks do not certify full GPU feasibility.

Old main pipelines remain available for compatibility but are not the active
experiment. Their datasets/settings must not be mistaken for experiment_config.yaml.

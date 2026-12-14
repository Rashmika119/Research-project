# E2 and E3: Does a residual connection improve graph refinement?

Run these two experiments independently on FB15k-237. Both combine graph embeddings with cached descriptions and pass the result through the same graph encoder a second time. **E2 uses the second pass alone. E3 adds its input back to its output.** That addition is the only intended model difference.

| Run | Branch | Colab launcher | Run tag |
|---|---|---|---|
| E2 | experiment/e2-independent-text | [Open E2](https://colab.research.google.com/github/Rashmika119/Research-project/blob/experiment/e2-independent-text/notebooks/experiment.ipynb) | controlled_fb15k237_e2_width32_seed0_validation_v2_run1 |
| E3 | experiment/e3-residual-refinement | [Open E3](https://colab.research.google.com/github/Rashmika119/Research-project/blob/experiment/e3-residual-refinement/notebooks/experiment.ipynb) | controlled_fb15k237_e3_width32_seed0_validation_v2_run1 |

Both use **notebooks/experiment.ipynb** and the root **experiment_config.yaml** from their own branch. The notebooks resolve the branch to a commit. Record the full SHA for each run. These are validation experiments, not final test scores.

## What changed and why

Original E0 training produced identical entity representations after the first ReLU went entirely to zero. In the 20-epoch recovery comparison at AdaGrad LR 0.01, removing explicit embedding L2 improved validation MRR from 0.109125 to 0.138448. E0 then reached 0.185257 at epoch 100. This motivates using the same settings for comparison, not a claim that they are optimal for E2 or E3.

Both branches move from LR 0.5 to 0.01 and embedding L2 0.01 to 0. Validation stays every five epochs. The resume checkpoint now follows that schedule instead of saving every epoch. Reports omit test scores. New v2 tags keep v1 checkpoints separate. Neither run loads E0, E1 or the other run's trainable weights.

## How the models work

G is a two-layer relational graph attention network (RGAT). Each pass applies layer 1, ReLU, dropout and layer 2. The second pass reuses both layers' weights. It consumes the fused entity matrix rather than a second random embedding table.

~~~text
Both: description ? frozen RoBERTa ? masked mean ? cached 768-vector
                                                  ?
                                   trainable projection 768 ? 32
                                                  ?
                                       TE (entity) or TR (relation)

E2: independent text                         E3: residual refinement
Random entity table X                        Random entity table X
          ?                                            ?
      G(X) = H                                     G(X) = H
          ?                                            ?
      U = H + TE                                   U = H + TE ????
          ?                                            ?         ?
      same G(U) = V                                same G(U) = V  ?
          ?                                            ?         ?
      Final = V                                    Final = V + U ??
          ?                                            ?
      ComplEx ? R + TR                             ComplEx ? R + TR
          ?                                            ?
      Logistic loss                                Logistic loss
~~~

R is the trainable relation table. Both models use the same projection module for entity and relation text within a run. Only the frozen pooled vectors are cached. The projection learns during training. Unlike E1, descriptions have no graph-conditioned prompts, so the pooled features do not change with the graph. Compatible caches may be reused across runs. Neither model has a fusion gate, refinement gate or warmup.

For a fixed training graph, H = G(X), U = H + TE and V = G(U). E2 outputs V; E3 outputs U + V. E3 provides a direct gradient path back to U and preserves the fused representation if V is near zero. It adds no learned parameters. It can also retain noisy text, so a gain is not guaranteed.

ComplEx splits each 32-vector into 16 real and 16 imaginary coordinates. For head h, relation r and tail t, the score is the real part of the sum of h? r? conjugate(t?). The objective averages log(1 + exp(?y score)) across positives (y = +1) and negatives (y = ?1). The implementation calls this regularized_logistic; the explicit penalty vanishes at coefficient zero.

## Shared protocol

| Setting | Both runs |
|---|---|
| Dataset | Full FB15k-237; 14,541 entities, 237 relations |
| Train / validation / test triples | 272,115 / 17,535 / 20,466 |
| Message graph | Training only, including inverses: 544,230 edges, 474 types |
| Seed / precision | 0, float32, deterministic algorithms |
| RGAT | 2 layers, 1 head, dropout 0.2, width 32 |
| Text | Frozen roberta-base, maximum 64 tokens, batch 256 |
| Optimizer | AdaGrad, LR 0.01, gradient clipping 1.0 |
| Explicit L2 / optimizer weight decay | 0 / 0 |
| Positive batch / micro-batch / accumulation | 4,831 / 4,831 / 1 |
| Negatives | 10 per positive |
| Schedule | 100 integrated epochs, no warmup, scheduler or early stopping |
| Training budget | 57 updates per epoch, last batch 1,579; 5,700 updates, 11,400 graph passes |
| Validation | Every 5 epochs, batch 512, filtered ranking with average ties |
| Selection | Highest scheduled validation MRR; earlier epoch wins ties |

## Run in Colab

1. Choose the link above. Use a fresh GPU runtime for each branch. Run setup in order, mount Google Drive and allow the repository and dependencies to download.
2. Check the printed branch, SHA, tag and variant (e2-independent-text or e3-residual-refinement). Confirm validation_only is true, LR is 0.01, L2 is zero and warmup is zero. Stop if you see the old v1 tag.
3. Verify split counts, pretrained files and dataset identity. Shared resources live under MyDrive/Research/scratch_pipeline_v1. Keep the same dataset and text revisions for both runs. To run optional offline checks, enable RUN_STATIC_CHECKS in the configuration cell.
4. Section 5 launches training. The first run may populate the pooled text cache. Watch GPU peak and elapsed time. Two graph passes retain more activations than E0. A 24 GB GPU is a reasonable starting point, not a measured minimum. Check a complete update and validation before budgeting the full run. Estimate remaining time using elapsed time across five representative epochs including validation.
5. Section 6 displays results and plots. Section 7 rebuilds reports from saved results without training. Start the other branch in a new runtime; either order works.

## Files and recovery

Look in **MyDrive/Research/controlled_ablation/<run tag>/runs/** using the exact tag above.

- experiment_config.json and dataset_manifest.json document the run. Logs are under the tag's logs directory.
- run/history.json records loss each epoch and validation at epochs 5, 10, ?, 100. Missing intermediate validation fields are expected.
- run/last.pt is for restarting. After a disconnect, use the same revision, data, settings, runtime identity and tag. Leave RESUME_INTERRUPTED and SKIP_COMPLETED enabled. If the branch advanced, set REPO_REF to the recorded SHA. Work since the last completed checkpoint may repeat.
- run/best.pt is for model selection. Do not resume a new experiment from it. A changed configuration requires a fresh tag.
- run/results.json should show final_epoch 100, optimizer_steps 5700 and test null. summary.json, metrics.csv, epochs.csv, steps.csv and research_analysis.md summarize the run. Known test facts participate in filtered ranking, but test queries are not scored.

## Compare the evidence

Record best-checkpoint validation scores, not the maximum of each metric across different epochs. Also compare the final epoch, tied queries, peak GPU memory and elapsed time. Blank entries below mean unmeasured.

| Model | Best epoch | MRR | Hits@1 | Hits@3 | Hits@10 |
|---|---:|---:|---:|---:|---:|
| E0 recovered | 100 | 0.185257 | 0.110265 | 0.201540 | 0.334873 |
| E2 | | | | | |
| E3 | | | | | |

Compute ?MRR = MRR(E3) ? MRR(E2). A positive difference favors the residual addition for this seed. E2 versus E0 changes both text integration and graph depth, so that difference cannot isolate text alone. One seed does not establish statistical significance. Keep held-out test scoring separate until the protocol is fixed.

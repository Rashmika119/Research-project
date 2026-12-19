# E0 and E2

G applies RGAT L1 with ReLU and dropout, then L2 without added activation.
H = G(X,A) uses train edges and inverse edges. E0 scores H and R directly.
E2 adds TE to H to form U, then computes E = U + G(U,A) and Rfinal = R + TR.
The second pass reuses both layers with fresh dropout masks.
TE and TR use one shared trainable 768 to 32 projection with dropout 0.1 after
cached masked means from frozen RoBERTa. Both models use ComplEx with 16 complex
coordinates. There are no gates, warmup, prompts or trained weight transfers.

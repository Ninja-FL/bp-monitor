# Matched FusionNet comparison amendment

This additive amendment follows the request to complete the three missing
original upstream FusionNet fits. Historical Phase 1–4 artifacts remain frozen.

Train the original four-token attention FusionNet from fresh initialization at
seeds 0, 1, 2 for exactly 32 epochs on the common development-training split.
Use the same recipe already completed by the eight developed fusion variants:
batch 64, AdamW (weight decay 0.05, betas 0.9/0.999, epsilon 1e-8), gradient
clipping at 1, float32, and a 1,472-update cosine OneCycle schedule with maximum
learning rate 0.002, pct_start 0.15, div_factor 25, final_div_factor 10,000,
cycle momentum 0.85–0.95. Fit no preprocessing statistics on validation.

Reuse the accepted M2 training-only preprocessing and target transform (training
means, scale 12), 309-dimensional tabular inputs, five-view mean-template cache,
shared sampler with data seed 10000 + model seed, waveform Gaussian noise 0.03
and modality dropout 0.15. The original model's four encoders and attention
readout remain unchanged. Shared externally sampled modality masks replace its
internal random mask draws during training, applying each mask exactly once.
The original unchanged forward is used in five-view inference. There are no
additional training examples, data exclusions, test predictions or test tuning.

Save clean training/validation predictions every epoch. Select each seed's
checkpoint by validation WMAE, with earliest improvement exceeding 1e-9; retain
epoch 32 as a separate supplement. Do not early-stop. Run all three fits before
checkpoint replay; record small numerical replay differences as diagnostics
(prediction tolerance 0.002 mmHg, metric tolerance 0.0002 mmHg).

The main fusion comparison is N02-02, N03-02, N04-02 and N05-01 through N10-01:
nine architectures, three seeds, 32 epochs, maximum LR 0.002, best-validation
checkpoint selection. The supplied raw-signal CNN–BiLSTM (N01-01) retains its
15-epoch official recipe as an explicit exception and remains eligible for DNN
selection. Retain the earlier learning-rate/duration explorations and fixed-final
ablation contrasts as historical supplements, rather than treating them as
equivalent rows in the matched main comparison.

Re-select the best raw three-seed DNN ensemble among these ten candidates and
the best eligible classical ensemble C01–C09. Search the original 11 blend
weights, alpha = 0, 0.1, …, 1, where alpha weights the DNN. Use validation WMAE,
ties within 1e-9 resolved by lowest candidate ID / smallest alpha. Freeze that
selection for postprocessing. Repeat unchanged training-only round correction,
subject averaging, exploratory stretch factors, and 10,000 paired whole-subject
bootstrap replicates (seed 20261022). The validation set is used for selection;
these are conditional development estimates, not independent test estimates.

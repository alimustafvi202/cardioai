# Manuscript Revision Status

The active manuscript source is `manuscript.tex`. Verified repository values have been inserted; items that require external author confirmation remain explicitly identified below.

## Resolved from repository evidence

- [x] Complete excluded-symbol set.
- [x] Training, validation, and test record lists.
- [x] Partition N/S/V/F/Q counts and totals.
- [x] Records 201 and 202 assigned to the same partition.
- [x] Test-set S and F support (119 and 18).
- [x] Butterworth order, cutoff frequencies, Nyquist normalization, and filtering stage.
- [x] Per-window normalization and absence of test-statistic fitting.
- [x] CNN/LSTM architecture details.
- [x] Grad-CAM target convolutional block.
- [x] Integrated Gradients 50-step configuration.
- [x] AdamW learning rate, PyTorch default weight decay, batch size, class weights, and early-stopping metric.
- [x] Recorded history lengths.
- [x] CNN per-class precision, recall, specificity, and F1.
- [x] Confusion-matrix and model-comparison figures.
- [x] Author affiliations and provided email addresses.
- [x] Repository link.
- [x] Ethics, conflict-of-interest, and funding statements.

## Requires author or external confirmation

- [ ] Separate architecture figure assets.
- [ ] Whether systematic correctly-versus-incorrectly and class-wise attribution analyses are completed.
- [ ] Run-specific model-initialization/training seeds.
- [ ] Whether focal-loss and weighted-CNN configurations are fully matched.
- [ ] Whether ablation preprocessing/training configurations are fully matched.
- [ ] Independent-seed repeats and matched-hyperparameter repetitions.
- [ ] Author confirmation of the shared email addresses for Attique Ahmed and Marwa Jee.
- [ ] External dataset/licensing compatibility for INCART/PTB-XL if used.
- [ ] Final bibliographic verification against journal/manuscript standards.

## Remaining scientific limitations

- The split seed is 42, but run-specific training seeds are not recorded.
- The executed runs are CPU-only and not independent-seed repeats.
- The aggregate bootstrap is not patient-clustered.
- S and F test support is sparse.
- No systematic XAI correctness/class analysis or external/prospective clinical validation is reported.

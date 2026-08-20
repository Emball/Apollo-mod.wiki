# Changes and Improvements

This page documents every meaningful change made in this fork relative to the original [JusperLee/Apollo](https://github.com/JusperLee/Apollo) codebase.

---

## Performance

### Per-batch `torch.cuda.empty_cache()` removed

The original training loop called `torch.cuda.empty_cache()` on every single training step. This forces the CUDA memory allocator to release all free blocks back to the driver, destroying PyTorch's caching allocator entirely and causing a full device synchronization each iteration. On Windows/WDDM, where driver-level `cudaMalloc`/`cudaFree` are significantly slower than on Linux, this was the single largest bottleneck — reducing training speed from 100+ it/s to under 1 it/s. It is now only called in the OOM recovery path.

### Hann window allocations eliminated

The frequency discriminator previously allocated 7 new GPU tensors per forward call (one per frequency band), and the discriminator is called 3 times per training step — 21 GPU allocations per step, none of which were cached. The same issue existed in the generator loss module for both Hann windows and high-frequency weight tensors. All of these are now cached as plain Python dicts of pre-computed tensors and moved to device on first use. They are intentionally not registered as `nn.Module` buffers, which would cause them to be written into every checkpoint unnecessarily.

### Gradient checkpointing scoped to BSNet only

The original implementation applied gradient checkpointing to the `FrequencyDiscriminator` in addition to `BSNet`. This caused two problems: the discriminator was being run twice per call (once under `torch.checkpoint` for backward recomputation, and once under `torch.no_grad()` for feature map harvesting), and the feature-matching loss was receiving no discriminator gradients since the harvesting pass had gradients disabled. Checkpointing is now applied to BSNet layers only.

### Epoch-level logging replaced with scalar accumulator

PyTorch Lightning's `on_epoch=True` logging parameter caches GPU tensors across the entire epoch, causing monotonically growing memory usage (PL issue #4556). All training and validation logging now uses manual `float` accumulators (`loss.item()`) with no GPU tensor retention.

### DataLoader prefetching enabled

The training DataLoader now uses `persistent_workers=True` (workers survive across epochs rather than being torn down and respawned) and `prefetch_factor=2` (disk I/O overlaps with GPU compute).

---

## Correctness

### Scheduler double-step on resume fixed

The learning rate schedulers were being stepped inside `training_step` guarded by `is_last_batch`. On resume, this guard could fire on the first batch of the resumed epoch depending on how PyTorch Lightning restored the dataloader state, causing an immediate LR decay and a visible loss jump at the start of every resumed run. Scheduler stepping is now handled in `on_train_epoch_end`.

### Validation index locking persisted across resumes

The validation audio monitoring system selects a fixed set of reference chunks after the first val run and saves those same chunks every subsequent run, enabling direct comparison across checkpoints. Previously this selection was stored only in instance memory and was lost on every resume, causing the reference set to re-randomize. The locked indices are now written into the checkpoint via `on_save_checkpoint` and restored on load.

### Validation song diversity fixed

The original validation dataloader used `shuffle=False`, which combined with `limit_val_batches` caused all validation batches to be drawn from the first song alphabetically. The val dataloader now shuffles, and the batch passes the dataset index directly rather than relying on batch position arithmetic, so the locking system works correctly regardless of shuffle order.

### Gradient accumulation final batch flush

When `grad_accum_steps > 1` and the number of training batches per epoch is not evenly divisible, the final partial accumulation window was never flushed and those gradients were discarded. `on_train_epoch_end` now flushes any pending partial accumulation.

### Chunk cache invalidation

The original codebase checked only for the existence of chunk files to decide whether to skip re-chunking. Changing `segment_sec`, `align_data`, or `fixed_delay` in the config would silently reuse stale chunks from a previous run with different parameters. A `.manifest.json` is now written after each successful chunk run and verified at train start. Parameter changes automatically trigger a full re-chunk.

### Validation dataset length mismatch

`FullLengthPairDataset` previously computed the segment index only from the LQ file length. If the HQ file was shorter, loading would silently read past the end. Segment count is now computed from `min(lq_frames, hq_frames)`.

### Discriminator mono input handling

After `stereo_alternation` augmentation, the model outputs a `(B, 1, T)` mono tensor. The discriminator was asserting `nch == self.nch` (2) and crashing. It now uses `.expand()` to broadcast mono input to the expected channel count before processing.

---

## Inference

### Auto-selects best checkpoint

When `--weights` is not provided, inference now scans all timestamped run folders for the config's experiment name, parses the `val_loss` value from each checkpoint filename, and selects the best one automatically. Explicit `--weights` always takes priority.

### CLI arguments take priority over config

Previously, `--conf_dir` would unconditionally overwrite any CLI arguments with config values, making it impossible to override individual parameters at inference time. Config values now only fill in parameters that were not explicitly provided on the command line.

### Overlap validation

`overlap_sec` is now validated at startup: must be >= 0 and strictly less than `chunk_sec`, with a clear error message if the constraint is violated.

### Input normalization

Input audio is normalized by peak amplitude before chunked inference and rescaled back after. This matches the normalization applied during training preprocessing and ensures hot MP3 transients that decode above 1.0 are handled correctly rather than being silently clipped. Output is 32-bit float WAV with no integer ceiling.

---

## Data Pipeline

### Stereo alternation augmentation

Apollo processes one channel at a time. The original codebase handled this by picking a random stereo channel per sample. This was replaced with a deterministic alternation by sample index (even index L, odd index R), giving the model balanced and systematic exposure to both channels across every epoch rather than randomly clumping.

### Augmentation renamed

The `mono_channel` augmentation key was renamed to `stereo_alternation` to accurately reflect what it does. The previous name described the output format rather than the behavior.

---

## Security

### Safe checkpoint loading

All `torch.load` calls now use `weights_only=True`, preventing arbitrary code execution from malicious checkpoint files. Checkpoints must deserialize to a plain dictionary.

### Strict state dict loading in test

`test.py` now uses `strict=True` when loading state dicts. Architecture mismatches surface as an explicit error rather than silently keeping random weights.

---

## Code Quality

### Dead code removed

The following had no callers anywhere in the codebase and were removed: `RMVN` class in `apollo.py`, `load_state_dict_in_audio`, `_unsqueeze_to_3d`, and `pad_to_appropriate_length` in `base_model.py`, unused `numpy` imports in `frequencydis.py` and `inference.py`, the nonexistent `GullFullband` entry in `models/__init__.py`, and the entire `musdb_moisesdb_datamodule.py` module.

### `test.py` model class corrected

`test.py` was instantiating `GullFullband`, a class that does not exist in the codebase. It now correctly instantiates `Apollo` with `.eval()` called before inference.

### `matrix.py` EPS argument wired up

`MultiSrcNegSDR` accepted an `EPS` constructor argument but ignored it, always using a hardcoded value internally. The argument now propagates correctly.

### LAME auto-detection removed

The original fork attempted to automatically detect and compensate for MP3 encoder delay by reading LAME header metadata via `mutagen`. This was unreliable and added a dependency. It is now replaced by a simple fixed offset: set `align_data` to an integer sample count in your config, or `false` to disable. iTunes-encoded MP3s consistently use a 1057-sample delay.

---

## Training Monitor

### Custom step printer replaces TQDM

TQDM is disabled. A custom `StepPrinter` callback prints one line per training batch with wall-clock measured it/s. Val time is excluded from the rate calculation so the number stays accurate before and after val runs. On resume mid-epoch, the timer starts fresh from the first batch of the new session, so inflated rates from PL restoring a mid-epoch position are no longer reported.

### Validation evaluation set is now fixed and stratified

Previously the val dataloader shuffled every run, meaning the loss was computed on a different random sample of chunks each time — introducing run-to-run variance that made it difficult to compare checkpoints. The val evaluation set is now locked after the first val run. Chunk selection is stratified by song (equal chunks per song, and by extension equal bit rate coverage). The locked indices are persisted in the checkpoint and restored on resume, so the same fixed set is used for the entire duration of training. Any change in val loss is purely the model changing, not sampling variance.

### Val audio output is now LQ/HQ/Restored triplets

Previously only the restored output was saved. Each val run now saves three files per reference chunk: `SongName_LQ.wav`, `SongName_HQ.wav`, and `SongName_Restored.wav`. Reference chunks are loaded directly from disk rather than relying on the val dataloader shuffle to happen to draw them, so triplets are guaranteed every val run.

---

## Model Quality

### Discriminator frequency window weighting

The original discriminator averaged outputs equally across all 7 frequency windows (32, 64, 128, 256, 512, 1024, 2048 samples). Smaller windows resolve higher frequencies and short transients better but produce noisier gradients. A set of inverse-proportional weights is now applied — smaller windows receive higher weight — so the discriminator loss is more sensitive to high-frequency detail and transient accuracy.

### High frequency boost in generator spectral loss

The `freq_MAE` spectral loss originally penalized all frequency bins equally. A configurable `hf_boost` multiplier now applies extra penalty to bins above a threshold ratio of the Nyquist frequency. With the default `hf_boost: 1.5`, the upper half of each STFT's frequency range is penalized 1.5x more heavily than the lower half. This counteracts the natural energy bias of audio toward low frequencies and encourages the model to prioritize reconstruction of high frequency content that is most audible as compression artifacts. Both `hf_boost` and `hf_threshold_ratio` are configurable per-run in the yaml config.

### `reverse_sign` tensor registered as module buffer

In `apollo.py`, the complex-domain sign-flip tensor was constructed from a numpy array on every forward pass and moved to the current device. It is now a registered buffer, initialized once at construction time and automatically moved with the model.

### Perceptual validation metrics added

SI-SDR measures mathematical waveform fidelity but has low correlation with perceived audio quality in generative restoration tasks. Two additional metrics are now computed alongside SI-SDR during every val run and logged to TensorBoard:

**Multi-scale log-STFT loss (`msstft`):** Computes the L1 distance between the log-magnitude spectrograms of the restored output and the HQ reference across three STFT scales (2048, 1024, 512 samples). Log-magnitude approximates how human hearing weights frequency content, making this more perceptually relevant than SI-SDR for audio quality assessment. Lower is better.

**Spectral flatness ratio (`sfr`):** Computes the ratio of spectral flatness (geometric mean / arithmetic mean of the power spectrum) in the 8–22 kHz band between the restored output and the HQ reference. Noise has high spectral flatness (energy spread evenly), musical content has low flatness (energy concentrated at harmonics). A rising SFR above ~1.05 indicates the model is injecting noise into the high frequencies rather than reconstructing content — an early warning of overfitting before it appears in SI-SDR numbers.

All three metrics appear together in the console after each val run:

```
 [val] sisdr=-25.341  msstft=0.3421  sfr=0.9912  (42.3s)
```

SI-SDR remains the metric used for checkpoint selection and early stopping. The perceptual metrics are observational signals for training monitoring.

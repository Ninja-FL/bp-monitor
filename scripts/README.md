# Track 1 baseline runner

Run the downloaded CNN–BiLSTM with batch progress bars, persistent training records,
checkpoints and a checked submission CSV. The original `Baseline.py` and
`Data_Loader.py` remain unchanged.

## Environment

```bash
conda activate bp-monitor
```

The verified environment already includes `tqdm==4.70.1`, PyTorch, NumPy, SciPy,
PyTorch Lightning and Matplotlib. No additional installation is needed. If setting
up a different environment, install missing progress/plotting dependencies with:

```bash
python -m pip install tqdm matplotlib
```

The baseline also requires `numpy scipy torch pytorch-lightning`; install the
appropriate GPU-enabled PyTorch build for the machine. Lightning remains required
by the supplied loader's imports even though this runner uses plain PyTorch.

## Run with the supplied baseline settings

From the project root:

```bash
python scripts/run_track1_baseline.py --device cuda
```

Defaults are **15 epochs, batch size 16, Adam with learning rate 0.001, equal-weight
Smooth L1 loss, and seed 42**. All labelled training subjects are used; the supplied
target-scaling constants are retained. The model uses 16 PPG channels, ECG and four
demographic features. The added seed and runtime bookkeeping do not make this an
exact reproduction of an organiser result: no organiser seed or test score is known.

The progress bar shows the current epoch, batches completed, elapsed time, ETA,
running loss and weighted MAE. The console and `run.log` also show separate SBP/DBP
MAEs periodically. These **training metrics accumulate predictions made during
updates, with dropout active**; they are not held-out scores or fixed-model training
set evaluations. The training loss remains the supplied equal-weight objective;
the reported weighted MAE is `0.6 * SBP_MAE + 0.4 * DBP_MAE` in mmHg.

After training, the last checkpoint generates `final_submission.csv`. Its IDs and
order must exactly match the sample submission, and BP values are rounded to one
decimal place as in the official baseline. Hidden test labels are unavailable, so
the runner does not report test error or upload a submission.

For a named run and parallel data loading:

```bash
python scripts/run_track1_baseline.py \
    --device cuda \
    --epochs 15 \
    --batch-size 16 \
    --lr 0.001 \
    --num-workers 4 \
    --run-dir runs/baseline_full_01
```

`--num-workers` defaults to 0, matching the supplied loop. The official loader
caches only its most recently accessed subject; shuffled training rereads MAT
files, so more workers may help when loading limits throughput. Worker processes
use the `spawn` start method. A final singleton training batch is merged into the
preceding batch because demographic batch normalization needs at least two
examples. All records are retained; that last batch can contain `batch_size + 1`.

## Optional local validation

To monitor predictions on unseen participants, hold out a fraction of the official
training subjects:

```bash
python scripts/run_track1_baseline.py \
    --device cuda \
    --val-fraction 0.2 \
    --skip-predict \
    --run-dir runs/baseline_validation_01
```

This is an **adapted baseline**. The seeded split keeps every recording from a
subject together. Target means and population standard deviations are recomputed
using only the fitting subjects. Validation runs after each epoch with dropout
disabled. `best.pt` is selected by validation weighted MAE; `last.pt` always stores
the most recently completed epoch.

Omit `--skip-predict` to generate test predictions from `best.pt` after validation.
That model has only seen the fitting portion of training subjects; the runner does
not automatically refit on all subjects. A full-data final fit should be a separate
run with its chosen epoch budget. One internal split is not a frozen cross-validation
protocol or an estimate of the private leaderboard score.

## Output records

Each run defaults to a new London-time-stamped directory under `runs/`. An existing
`--run-dir` is refused to prevent overwriting previous results. The default output
directory is ignored by Git; validation predictions contain individual reference BP
values and should stay with the research data.

| File | Contents |
|---|---|
| `run.log` | Start settings, periodic progress, epoch summaries and errors |
| `config.json` | Arguments, seed, split counts, target order/scales, model parameter count, Git commit and source hashes |
| `environment.json` | Python, installed package versions, platform, GPU and CUDA/cuDNN versions |
| `splits.json` | Exact fitting, validation and test subject assignments |
| `data_manifest.csv` | Input filenames, sizes and modification times; this is an inventory, not a content checksum |
| `source/` | Copies of the runner, supplied model and loader used for this run |
| `batches.csv` | Every training/validation batch's loss, running record-weighted metrics and elapsed time |
| `epochs.csv` | Epoch training/validation metrics, learning rate, epoch duration and peak allocated GPU memory |
| `last.pt` | Last completed epoch's model, optimizer, configuration and metrics |
| `best.pt` | Best validation checkpoint, only when validation is enabled |
| `best_val_predictions.csv` | Unrounded predictions and reference BP for the best validation epoch |
| `learning_curves.png` | Loss and weighted-MAE curves after training completes |
| `final_submission.csv` | Test predictions, unless `--skip-predict` is set |
| `summary.json` | Running/completed/failed/interrupted status, last completed epoch, best validation result and duration |

Batch/epoch CSVs are flushed as training progresses. Checkpoints are replaced
atomically after each completed epoch. On a Python error or Ctrl+C, logs and the
last completed checkpoint remain and `summary.json` records the interruption.
A forced process kill or power loss can leave the status as `running`. Automatic
resumption is not implemented; checkpoints preserve model and optimizer state but
not the full random/data-loader state required for exact continuation.

For terminal sessions that cannot display progress bars, use `--no-progress`;
text/CSV logging continues. Adjust `--log-every` to change the console/file reporting
interval, without changing batch CSV recording. `--device cuda` fails clearly if
the GPU is unavailable; the default `--device auto` can fall back to CPU.

```bash
python scripts/run_track1_baseline.py --help
python -m unittest discover -s tests -v
```

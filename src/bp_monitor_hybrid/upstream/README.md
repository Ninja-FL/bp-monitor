# BHI 2026 Data Challenge, Track 1: multimodal fusion pipeline

Snapshot blood pressure from 16-channel PPG, ECG, accelerometer and demographics.
Everything here was run end to end on 5 October 2026. The organisers' files
(`Baseline.py`, `Data_Loader.py`, `Sample_Submission.csv`) are untouched, and
all data is read through `Data_Loader.py` (`load_subject_segments`).


## How the fusion works

1. **`01_extract.py`** loads every subject with `Data_Loader.py` and reduces
   each 1-minute recording to heartbeat-averaged waveforms and about 150 numbers:
   - PPG: pulse shape, strength and timing for each of the 4 colours, and differences between colours
   - ECG: pulse arrival time (R-peak to pulse) per colour, heart-rate variability
   - accelerometer: posture, movement, heartbeat recoil
   - demographics: age, sex, height, weight, BMI, medication
2. **`02_train_gbm.py`** (feature-level fusion): LightGBM takes the numbers from
   all modalities together.
3. **`03_train_fusion.py`** (network fusion): one encoder per modality (PPG
   waveforms, ECG-aligned waveforms, accelerometer, table of numbers) produces a
   token each; a Transformer layer attends across the four tokens. Modalities
   are randomly blanked during training so a noisy ECG does not break it.
4. **`04_blend.py`** averages the two models, gives each subject one value
   (the 4 to 5 recordings of a subject differ by only about 2 mmHg), and adds the
   small round pattern (first reading about 1 mmHg higher).

## What each modality contributes

LightGBM, subject-averaged MAE:

| Inputs | MAE | SBP error | DBP error |
|---|---|---|---|
| demographics only | 7.41 | 8.01 | 6.50 |
| signals only (PPG + ECG + accelerometer) | 7.80 | 9.06 | 5.91 |
| demographics + accelerometer | 7.36 | 7.97 | 6.45 |
| demographics + ECG | 7.00 | 7.60 | 6.10 |
| demographics + PPG | 6.67 | 7.52 | 5.40 |
| demographics + PPG + ECG | 6.59 | 7.38 | 5.39 |
| all four | 6.61 | 7.40 | 5.41 |

- Demographics carry the most (age alone is about a quarter of the model's
  splitting gain for SBP). PPG is the most useful signal, ECG timing adds a
  little on top, and the accelerometer adds nothing measurable.
- In the network, the waveform encoders add at most about 0.07 over the table
  branch alone (6.77 vs 6.70 to 6.75), and attention fusion and plain concatenation
  are indistinguishable (6.75 vs 6.70, single runs, noise about 0.03; these
  comparison runs predate the switch to `Data_Loader.py`, which moved scores by
  about 0.01). The
  network is in the blend because it makes different errors from LightGBM, not
  because it reads the waveforms better.
- Tried without gain: principal components of the waveforms as extra features,
  breathing and slow-wave measures, timing differences between the 4 sensor
  sites, training the network as a correction on top of LightGBM, longer
  training (30 epochs was worse than 8).

## The AAMI question (decides which file to keep)

The data description says the test set "strictly meets" the AAMI/ISO 81060-2
BP distribution. That standard requires at least 20% of readings with SBP of 140 or
more and 5% with 160 or more. The training set has 6% and 0.6%. If the test set
really is enriched like that, every model's error rises to about 8 (leaderboard
0.11), and predictions should be less cautious at the high end.

The test subjects' age, medication rate and predicted BP look like the
training set, which mildly favours "not enriched", but 100 subjects cannot
settle it.

| File | If test is like training | If test is AAMI-enriched |
|---|---|---|
| `sub_blend.csv` | 6.53 (0.133) | 8.08 (0.110) |
| `sub_blend_aami.csv` | 6.66 (0.131) | 7.81 (0.114) |

Suggested use: upload both once. If `sub_blend_aami.csv` scores higher on the
public leaderboard, the test set is enriched and that is the file to keep;
otherwise keep `sub_blend.csv`. The score level alone is a weak signal, because
with about 50 public subjects the score can vary by about 0.02 either way.

## Run it yourself

```bash
cd "<this folder>"
pip install -r requirements.txt   # on a Mac, LightGBM also needs: brew install libomp

python 01_extract.py        # ~1.5 minutes on 4 cores; loads all 1,000 subjects via Data_Loader.py, writes cache/
python 02_train_gbm.py      # 1-2 minutes; prints the modality table
python 03_train_fusion.py   # ~10 minutes on a laptop CPU
python 04_blend.py          # seconds; writes sub_blend.csv and sub_blend_aami.csv
```

`cache/` and `preds/` already hold the results of these steps, so
`04_blend.py` works straight away. `experiments_log.csv` lists every score.

## Check on the competition page

1. **Using a subject's other recordings.** Predictions are averaged over each
   test subject's 4 to 5 recordings. No labels are involved, but if the rules
   require each recording to be predicted on its own, set
   `SUBJECT_AVERAGE = False` at the top of `04_blend.py` and rerun it; the
   blend then scores 6.66 instead of 6.53.
2. **Data loading.** Signals, targets, IDs and demographics all come from
   `Data_Loader.py`. It needs `torch` and `pytorch_lightning` installed even
   though `01_extract.py` only uses its loading function. The loader hands the
   accelerometer back padded with zeros to the PPG length; `01_extract.py`
   keeps the real first 60 seconds.
3. **Deadline, daily submission limit, number of final submissions, team rules.**

## Not tested

The network script was run in a cloud workspace, not on this Mac. The other
three scripts were rerun in this folder and reproduce the delivered files.

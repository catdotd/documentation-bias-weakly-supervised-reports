# Documentation Bias in Weakly Supervised Multi-Label Clinical Text Classification

This repository contains the code for a study of documentation bias in weakly supervised multi-label classification of chest radiograph reports. It includes the experiment code, the analysis scripts, the tests, and the tools used to produce the NegBio assertion states.

## Project summary

Radiology report labelers mark each finding as positive, negated, uncertain, or not mentioned, and classifiers trained on these labels often treat a finding that is not mentioned as absent. The project tests if a model that also learns which findings a report mentions recovers hidden training labels better than standard methods for incomplete labels.

- **Data.** 3,927 chest radiograph reports from the Indiana University collection on Open-I, with reference labels from the collection's MeSH codes for pleural effusion, opacity, and cardiomegaly. NegBio assigns each finding an assertion state, and a finding counts as mentioned when its state is positive, negated, or uncertain.
- **Model.** A CXR-BERT-specialized encoder shared by two heads. The label-state head predicts if each finding is present and is trained on the visible labels only. The report-observation head predicts if the report mentions each finding and is trained on the NegBio states of every report.
- **Experiments.** 9 methods, 8 label-withholding settings, 2 text settings, and 5 seeds give 720 training runs. A sensitivity check retrains two methods for 6 epochs (20 runs).

## Repository contents

Experiment code:
- `docbias.py` is the one shared code file. It loads the data, builds the splits and the withheld labels, defines the model, the nine training losses and the metrics, and runs and saves each training run. The notebook and every script import it. Do not edit it: every result records a fingerprint of this file, and an edited copy is refused when it meets results made with the original.
- `run_grid_cli.py` runs one stage of the experiment (the epoch pilot, the grid, the checks) from the Terminal.
- `run_long.sh` starts `run_grid_cli.py` for a long stage and restarts it after a crash or a memory stop.
- `run_sensitivity.py` runs the 6-epoch sensitivity check.
- `documentation_bias_project.ipynb` walks through the data, the label audit, the withholding, the model and a small test run, using `docbias.py`. Long runs are started from the Terminal, never from the notebook.

Analysis code (these scripts train nothing):
- `analysis.py` makes the result tables, the statistical tests and the figures from `outputs/results.csv` and `outputs_sensitivity/results.csv`.
- `control_split.py` splits the difference between the proposed model and its shuffled control by group of test reports (ruled out, not mentioned, other).
- `split_check.py` splits the not-mentioned test reports into those with and without a general normal statement.
- `unmentioned_positives.py` finds the reports labeled present that NegBio found no mention of, and how each method ranks them.

NegBio tools (`negbio_tools/`):
- `write_negbio_inputs.py` writes one text file per report for NegBio.
- `patch_dependency_conversion.py` and `patch_compound.py` apply the two code changes made to the installed NegBio.
- `mention_phrases_custom/` holds the mention phrases NegBio uses. The opacity list (`airspace_opacity.txt`) is reduced to match the MeSH definition of opacity. The pleural effusion and cardiomegaly lists are NegBio's own.
- `run_negbio.sh` runs NegBio on all reports, and `negbio_to_csv_all.py` converts its output into the states file `docbias.py` reads.
- `negbio_rules_reference.md` (in the main folder) lists the mention phrases and explains how NegBio assigns a state.

Tests:
- `test_resume.py` and `test_sensitivity.py` check that interrupted runs resume with identical results and that the scripts refuse to mix code, data or settings. They use a tiny test model and write only to folders named `outputs_test*`.
- `test_determinism.py` and `test_cpu_repeat.py` measured that training on the CPU repeats exactly, which is why every run uses the CPU.
- `test_v20_mac.py` checks the sentence masking, the positive-unlabeled mixup input and the exact repeat of all nine methods on the real data.
- `test_gradients.py` is the gradient diagnostic reported in the paper. It measures, on training data, the size and direction of the label-loss and observation-loss gradients on the shared encoder.

## What is not in this repository

- **The Open-I reports.** The collection is licensed CC BY-NC-ND 4.0, so each user downloads it (see Data below). Files that contain report text, such as the manual review files, are left out for the same reason.
- **The NegBio states file** (`negbio_states_all.csv`). It is made from the reports, and Step 1 below regenerates it.
- **The result files.** Steps 2 to 4 below recreate them in `outputs/`, `outputs_sensitivity/`, `outputs_gradient_test/` and `analysis_outputs/`.
- Logs, test folders and earlier versions of the code.

## Requirements

- Python 3.13 for the experiments. The results were produced with Python 3.13.1 on a Mac CPU with 8 threads. Install the packages with `pip install -r requirements.txt`. The file pins the exact versions used.
- A separate Python 3.7 environment for NegBio, with Java. NegBio and its parser are old and need their own environment. The author used an x86 Miniforge environment under Rosetta on an Apple silicon Mac.
- The CXR-BERT-specialized model from Hugging Face. `docbias.py` loads the stored copy and records its exact version, so download it once before the first run:

  ```
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/BiomedVLP-CXR-BERT-specialized')"
  ```

## Data

Download the radiology reports of the Indiana University chest X-ray collection from the Open-I FAQ page (https://openi.nlm.nih.gov/faq.php). Unpack the archive so that the folder `ecgen-radiology`, with 3,955 XML files, sits in the repository folder. A different location can be set with the environment variable `OPENI_DIR`.

## Step 1. Produce the NegBio assertion states

Run these commands from the repository folder.

1. Install NegBio from https://github.com/ncbi-nlp/NegBio into the folder `~/NegBio`, in its own Python 3.7 environment, following its installation instructions. `run_negbio.sh` expects NegBio in `~/NegBio` and the parser model in `~/.local/share/bllipparser`.
2. In the NegBio environment, apply the two code changes. The first restores the conversion to universal dependencies that NegBio's negation rules need. The second lets a word that only modifies a noun, such as "heart" in "the heart silhouette is not enlarged", take the assertion of that noun.

   ```
   python negbio_tools/patch_dependency_conversion.py
   python negbio_tools/patch_compound.py
   ```
3. Write the input files. This works with any Python 3 and writes 3,927 files to `~/negbio_in`.

   ```
   python3 negbio_tools/write_negbio_inputs.py
   ```
4. In the NegBio environment, run NegBio with the project's mention phrases. The path must be absolute, because the script changes into `~/NegBio`.

   ```
   MENTION="$PWD/negbio_tools/mention_phrases_custom" bash negbio_tools/run_negbio.sh
   ```
5. Convert the output. This writes `~/negbio_states_all.csv`, the file `docbias.py` reads. A different location can be set with the environment variable `NEGBIO_CSV`.

   ```
   python negbio_tools/negbio_to_csv_all.py
   ```

## Step 2. Run the experiment grid

Run these commands from the repository folder with the Python 3.13 environment active. On macOS, `caffeinate -dimsu` keeps the computer awake during a long stage. On other systems, leave it out.

1. Show what is done and what is left, at any time:

   ```
   python3 run_grid_cli.py status
   ```
2. Run the epoch pilot. It trains the proposed model and the masked loss for 6 epochs on seeds 0 to 2 and fixes the epoch count with a rule set before it ran. The rule asked for 6 epochs, and the preset cap of 4 applies to every method. The result is saved in `outputs/pilot_epochs.json`.

   ```
   caffeinate -dimsu bash run_long.sh pilot
   ```
3. Run the grid for seed 0, check it, and record the approval. The check repeats two runs to confirm identical predictions. The remaining seeds refuse to start without the approval.

   ```
   caffeinate -dimsu bash run_long.sh grid-seed0
   python3 run_grid_cli.py check --seeds 0
   python3 run_grid_cli.py approve-seed0 --note "who checked seed 0 and what was checked"
   ```
4. Run seeds 1 to 4 and check all runs:

   ```
   caffeinate -dimsu bash run_long.sh grid-rest
   python3 run_grid_cli.py check --seeds 0,1,2,3,4
   ```

Every finished run is saved at once, so a stop loses at most the run in progress, and the same command resumes where it stopped. A number of hours after the stage name, such as `bash run_long.sh grid-rest 8`, stops the stage cleanly after that time. A stage refuses to start if the code, the data or the software environment differs from the one that made the pilot. In that case, `python3 run_grid_cli.py archive --reason "..."` moves the old results out of `outputs/` without deleting them.

## Step 3. Run the sensitivity check

The grid uses 4 epochs, while the pilot rule asked for 6. This check retrains the masked loss and the proposed model for 6 epochs in the masked-sentence setting under observation-dependent withholding (20 runs, about 5 hours on the author's Mac). It starts only when all 720 grid runs are finished.

```
caffeinate -dimsu python3 run_sensitivity.py run
python3 run_sensitivity.py check
python3 run_sensitivity.py compare
```

## Step 4. Run the analysis

`analysis.py` reads only the result files from Steps 2 and 3, so it does not need the data. The other three scripts import `docbias.py`, so they also need the Open-I reports and the NegBio states file.

```
python3 analysis.py
python3 control_split.py
python3 split_check.py
python3 unmentioned_positives.py
```

All four write into `analysis_outputs/`. The gradient diagnostic is a separate script that trains for two epochs on seed 0 and writes `outputs_gradient_test/gradient_test.json`:

```
python3 test_gradients.py
```

## Where each result in the report comes from

The scripts and the notebook write these files.

- Label audit table (reports per NegBio state): the notebook, section 3, saved as `outputs/audit_state_counts.csv` and `outputs/audit_crosstab_*.csv`.
- Selection of findings: `outputs/finding_selection.csv`.
- Main results table and the planned comparisons: `analysis_outputs/summary_by_method.csv` and `analysis_outputs/primary_comparison.csv`.
- Exploratory comparisons, including the shuffled controls: `analysis_outputs/exploratory_comparisons.csv` and `analysis_outputs/exploratory_direction_counts.csv`.
- Share of positive labels left visible by each mechanism: `analysis_outputs/mechanism_what_is_hidden.csv`.
- Accuracy of the report-observation head: `analysis_outputs/observation_head_auroc.csv`.
- Mean predicted probability by NegBio state: `analysis_outputs/pleural_effusion_mean_prediction_by_state.csv`.
- Opacity, cardiomegaly and calibration results: `analysis_outputs/by_finding/`.
- Gradient diagnostic: `outputs_gradient_test/gradient_test.json`.
- Sensitivity check: `analysis_outputs/sensitivity_comparison.csv`.
- Group split of the gap to the shuffled control: `analysis_outputs/control_split/`.
- General normal statements among not-mentioned reports: `analysis_outputs/split_check/`.
- Reports labeled present but not mentioned: `analysis_outputs/unmentioned_positives/predictions_per_run.csv`. The file `cases.csv` in the same folder also holds the report text, so it is kept out of the repository.

## Sources

- Open-I collection: D. Demner-Fushman et al., "Preparing a collection of radiology examinations for distribution and retrieval," Journal of the American Medical Informatics Association 23(2):304-310, 2016.
- NegBio: Y. Peng et al., "NegBio: a high-performance tool for negation and uncertainty detection in radiology reports," AMIA Joint Summits on Translational Science Proceedings, 2018. Code: https://github.com/ncbi-nlp/NegBio
- CXR-BERT-specialized: B. Boecking et al., "Making the most of text semantics to improve biomedical vision-language processing," ECCV 2022. Model: https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized

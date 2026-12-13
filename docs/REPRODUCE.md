# Reproducing the experiments

Run commands from the repository root. The commands below use one prepared
Python/CUDA environment. The entry points also provide `--help` without loading
pretrained models. Baseline training and feature extraction require one visible
CUDA device; the full staged pipeline uses Linux file locks.

## 1. Configure data and pretrained paths

Obtain the official [MNER-MI dataset](https://github.com/JinFish/MNER-MI) and the
local BERT-base-uncased, ViT-B/16, and Qwen2.5-VL-3B-Instruct files. Download the
models with their tokenizers/processors and configuration files, not weights only.
The extraction code loads them with `local_files_only=True`.

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MNER_DATA_DIR="$PWD/dataset/text"
export MNER_IMAGE_DIR="$PWD/dataset/images"
export MNER_BERT_MODEL="$PWD/pretrained_models/bert-base-uncased"
export MNER_VIT_MODEL="$PWD/pretrained_models/ViTB-16"
export MNER_QWEN_MODEL="$PWD/pretrained_models/Qwen2.5-VL-3B-Instruct"
export MNER_TEXT_RUN=outputs_vlm_gold/tpm_mi_llm_v1
export MNER_VISUAL_RUN=outputs_vlm_gold/tpm_qwen_visual_min28_v1
```

The backbone uses four ordered image slots and a 64-position WordPiece window.
The auxiliary states use the last aligned subtoken and a fixed seed-1234
projection to width 768. Image-conditioned features use original images before
the raw text, with no chat template, caption, or generated entity answer.

## 2. Train the backbone and text-input heads

```bash
python scripts/run_tpm_llm_v1.py --stage prepare --run "$MNER_TEXT_RUN" \
  --data-dir "$MNER_DATA_DIR" --image-dir "$MNER_IMAGE_DIR" \
  --bert-model "$MNER_BERT_MODEL" --vit-model "$MNER_VIT_MODEL" \
  --qwen-model "$MNER_QWEN_MODEL"
python scripts/run_tpm_llm_v1.py --stage smoke-base --run "$MNER_TEXT_RUN"
python scripts/run_tpm_llm_v1.py --stage smoke-features --run "$MNER_TEXT_RUN"
python scripts/run_tpm_llm_v1.py --stage features --run "$MNER_TEXT_RUN"
for model_seed in 1234 42 2026; do
  python scripts/run_tpm_llm_v1.py --stage baseline --seed "$model_seed" --run "$MNER_TEXT_RUN"
  python scripts/run_tpm_llm_v1.py --stage heads --seed "$model_seed" --run "$MNER_TEXT_RUN"
  if [ "$model_seed" = 1234 ]; then
    python scripts/run_tpm_llm_v1.py --stage calibrate --run "$MNER_TEXT_RUN"
  fi
done
python scripts/run_tpm_llm_v1.py --stage test-features --run "$MNER_TEXT_RUN"
python scripts/run_tpm_llm_v1.py --stage test-logits --run "$MNER_TEXT_RUN"
python scripts/run_tpm_llm_v1.py --stage evaluate --run "$MNER_TEXT_RUN"
```

Backbone settings: AdamW, batch 8, learning rate 5e-5, weight decay 0.01,
at most 15 epochs, development patience 3, and 1% linear warm-up. Auxiliary heads:
six epochs, batch 16, learning rate 1e-3, weight decay 0.01, gradient norm limit 1.
The script also fits a smaller linear-head control. Development calibration uses
seed 1234 and the grid `{0, 0.25, 0.5, 1}`, with smaller coefficients winning ties.
That coefficient is then fixed across the three seeds and test cohorts.

Main report: `$MNER_TEXT_RUN/evaluation/evaluation_report.json`.
Development-only pilots stop after the seed-1234 calibration and do not run the
three `test-*` / `evaluate` commands.

## 3. Fit image-conditioned 3B heads

This stage reuses the frozen backbone checkpoints and text-input results above.
Its output directory must be separate from, and not nested within, the source run.

```bash
python scripts/run_tpm_qwen_visual_v1.py --stage prepare \
  --run "$MNER_VISUAL_RUN" --source-run "$MNER_TEXT_RUN" \
  --min-pixels 3136 --max-pixels 200704 --max-input-tokens 2048 --shard-size 64
python scripts/run_tpm_qwen_visual_v1.py --stage smoke --run "$MNER_VISUAL_RUN"
python scripts/run_tpm_qwen_visual_v1.py --stage features --run "$MNER_VISUAL_RUN"
for model_seed in 1234 42 2026; do
  python scripts/run_tpm_qwen_visual_v1.py --stage heads --seed "$model_seed" --run "$MNER_VISUAL_RUN"
  if [ "$model_seed" = 1234 ]; then
    python scripts/run_tpm_qwen_visual_v1.py --stage calibrate --run "$MNER_VISUAL_RUN"
  fi
done
python scripts/run_tpm_qwen_visual_v1.py --stage test-features --run "$MNER_VISUAL_RUN"
python scripts/run_tpm_qwen_visual_v1.py --stage test-logits --run "$MNER_VISUAL_RUN"
python scripts/run_tpm_qwen_visual_v1.py --stage evaluate --run "$MNER_VISUAL_RUN"
```

Image-conditioned extraction processes one post at a time and saves verifiable
feature shards. Short image edges are enlarged to at least 28 pixels before the
native processor; inputs over the text/multimodal budget are rejected, not silently
truncated. Main report: `$MNER_VISUAL_RUN/evaluation/comparison_report.json`.

## 4. Image replacement and paired intervals

```bash
export MNER_DIAG_RUN=outputs_vlm_gold/tpm_qwen_diagnostics_v1
python scripts/evaluate_tpm_qwen_diagnostics_v1.py --stage prepare \
  --run "$MNER_DIAG_RUN" --visual-run "$MNER_VISUAL_RUN" \
  --mismatch-seed 1234 --bootstrap-seed 1234 --bootstrap-replicates 10000
for diag_stage in analyze smoke features logits evaluate; do
  python scripts/evaluate_tpm_qwen_diagnostics_v1.py --stage "$diag_stage" --run "$MNER_DIAG_RUN"
done
```

`analyze` uses cached predictions on CPU. The remaining stages use the fitted
heads, the original backbone emissions, and a fixed donor-image assignment;
only Qwen pixels change. Donors have matching valid-image counts and come from
different exact-text/image components. Bootstrap draws are shared across systems
and fitted seeds; model seeds are not resampled. The full and overlap-filtered
cohorts share predictions, so they are not independent replications.

Reports: `analysis/analysis_report.json` and `evaluation/mismatch_report.json`
under `$MNER_DIAG_RUN`.

## 5. Qwen 7B comparison

Obtain local Qwen2.5-VL-7B-Instruct weights separately. The supplied downloader
can be run with network access enabled for this command:

```bash
export MNER_QWEN7B_MODEL="$PWD/pretrained_models/Qwen2.5-VL-7B-Instruct"
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 \
  python scripts/download_qwen7b_v1.py --output "$MNER_QWEN7B_MODEL"
export MNER_7B_RUN=outputs_vlm_gold/tpm_qwen_7b_v1
python scripts/run_tpm_qwen_studies_v1.py --experiment 7b --stage prepare \
  --run "$MNER_7B_RUN" --visual-run "$MNER_VISUAL_RUN" --qwen7b-model "$MNER_QWEN7B_MODEL"
python scripts/run_tpm_qwen_studies_v1.py --experiment 7b --stage smoke --run "$MNER_7B_RUN"
python scripts/run_tpm_qwen_studies_v1.py --experiment 7b --stage features --run "$MNER_7B_RUN"
for model_seed in 1234 42 2026; do
  python scripts/run_tpm_qwen_studies_v1.py --experiment 7b --stage heads --seed "$model_seed" --run "$MNER_7B_RUN"
  if [ "$model_seed" = 1234 ]; then
    python scripts/run_tpm_qwen_studies_v1.py --experiment 7b --stage calibrate --run "$MNER_7B_RUN"
  fi
done
for study_stage in test-features test-logits evaluate; do
  python scripts/run_tpm_qwen_studies_v1.py --experiment 7b --stage "$study_stage" --run "$MNER_7B_RUN"
done
```

Both 7B auxiliary heads are fitted anew; the backbone, split, head width, training
schedule, and model seeds are shared with the 3B comparison. The 7B projection
maps 3,584-dimensional states to 768 dimensions. Report:
`$MNER_7B_RUN/evaluation/study_report.json`.

## Original shell launchers

The `.sh` launchers retain the original two-environment workflow: backbone and
CRF stages use Conda `base`, while feature extraction and head fitting use
`TPM_VLM_ENV`. Set `TPM_CONDA_BIN` to your Conda executable and `TPM_VLM_ENV` to
an existing compatible environment prefix. They do not install dependencies.

```bash
export TPM_CONDA_BIN=/absolute/path/to/conda
export TPM_VLM_ENV=/absolute/path/to/mner-vlm
export TPM_DATA_DIR="$MNER_DATA_DIR" TPM_IMAGE_DIR="$MNER_IMAGE_DIR"
export TPM_BERT_MODEL="$MNER_BERT_MODEL" TPM_VIT_MODEL="$MNER_VIT_MODEL"
export TPM_QWEN_MODEL="$MNER_QWEN_MODEL" TPM_RUN_DIR="$MNER_TEXT_RUN"
bash scripts/run_tpm_llm_v1.sh smoke
bash scripts/run_tpm_llm_v1.sh all
export TPM_SOURCE_RUN="$MNER_TEXT_RUN" TPM_VISUAL_RUN_DIR="$MNER_VISUAL_RUN"
bash scripts/run_tpm_qwen_visual_v1.sh all
bash scripts/run_tpm_qwen_diagnostics_v1.sh all
export TPM_QWEN7B_MODEL="$MNER_QWEN7B_MODEL"
bash scripts/run_tpm_qwen_studies_v1.sh all7b
```

Use fresh run directories after changing implementation or settings. Existing
stage artifacts are checked against their saved code/data/model bindings; do not
disable those checks to combine results from different recipes.

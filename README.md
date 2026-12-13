# Enhancing Multi-Image Named Entity Recognition with Frozen LLM Features

Research code for augmenting a trained multimodal NER tagger with frozen
Qwen2.5-VL language-decoder features. A supervised BIO head produces emission
updates; the original tagger and its CRF remain frozen during augmentation.

## Method

1. Train the TPM-MI backbone on the official MNER-MI training split and select its
   checkpoint using development data.
2. Extract frozen BERT or Qwen word features. Qwen supports either text-only input
   or native images followed by the unchanged post text.
3. Fit a LayerNorm + BiGRU + linear BIO head on the original training labels.
4. Center and clip the auxiliary logits, add them to the backbone emissions, and
   decode with the original CRF transitions.

The text-only setting describes the **auxiliary Qwen input**. The TPM-MI backbone
continues to use text and images in every configuration. The BiGRU head has
693,513 trainable parameters. The feature extractor, projection, backbone, and
CRF receive no augmentation gradients.

## Repository layout

| Path | Purpose |
| --- | --- |
| `modules/tpm_llm_v1/` | TPM-MI, frozen text features, auxiliary heads, and emission fusion |
| `modules/tpm_qwen_visual_v1/` | Native Qwen image-conditioned word features |
| `scripts/run_tpm_llm_v1.py` | Backbone and BERT/Qwen text-input experiments |
| `scripts/run_tpm_qwen_visual_v1.py` | Matched 3B text/image-input comparison |
| `scripts/evaluate_tpm_qwen_diagnostics_v1.py` | Cluster bootstrap and image-pixel replacement |
| `scripts/run_tpm_qwen_studies_v1.py` | 7B comparison and optional cached-score interpolation |
| `tests/` | CPU checks for alignment, fusion, CRF reuse, native VL states, and statistics |

## Setup

Full experiments require Linux, Python 3.11, one visible CUDA GPU, the MNER-MI
data, and local pretrained model directories. Model weights and datasets are
obtained separately. Install matching PyTorch/torchvision builds for your CUDA
environment, then:

```bash
git clone https://github.com/kikko-ke/llm-augmented-mner.git
cd llm-augmented-mner
python -m pip install -r requirements-vlm.txt
```

The native Qwen interface is tied to Transformers **4.51.3**. Qwen extraction uses
NF4 weights and bfloat16 computation; the visual tower uses bfloat16. Small CPU
tests do not require pretrained weights or dataset downloads:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Prepare the original files and local model directories:

```text
dataset/
  text/
    MNER-MI_train.txt
    MNER-MI_val.txt
    MNER-MI_test.txt
  images/
pretrained_models/
  bert-base-uncased/
  ViTB-16/
  Qwen2.5-VL-3B-Instruct/
  Qwen2.5-VL-7B-Instruct/     # optional size comparison
```

The official split sizes are 6,856 / 860 / 860. Keep the dataset's image names
and relative layout. Paths can be supplied explicitly to the Python entry points.
See **[docs/REPRODUCE.md](docs/REPRODUCE.md)** for the complete ordered stages,
configuration, outputs, and the original two-environment shell launchers.

## Reproducibility

Experiments bind code, data, pretrained files, and settings to a saved protocol.
Do not edit bound implementation files or change their paths during an existing
run. Use a new output directory for a changed recipe. Partial feature shards can
be reused; interrupted auxiliary-head training starts again from initialization.

Reported bootstrap intervals use shared exact-text/image-cluster draws with the
fitted model seeds fixed. They measure conditional sample uncertainty. The
protocol retains the recorded prior use of the public test split; it does not
describe the benchmark as an untouched holdout.

## Acknowledging the baseline

The backbone follows TPM-MI from Huang et al.,
*[MNER-MI: A Multi-image Dataset for Multimodal Named Entity Recognition in Social
Media](https://aclanthology.org/2024.lrec-main.1001/)*, LREC-COLING 2024.
The original implementation is [JinFish/MNER-MI](https://github.com/JinFish/MNER-MI).
This implementation uses batch-first image attention, one-pass WordPiece
tokenization, explicit missing-image masks, and full-original-word scoring. Its
scores should be compared against its own paired backbone checkpoints.

See [NOTICE.md](NOTICE.md) for attribution and [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)
for the SHA-256 hashes of the copied experiment implementation and tests.

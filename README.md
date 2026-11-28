# Vietnamese Handwritten OCR with DeepSeek-OCR
Parameter-efficient fine-tuning of DeepSeek-OCR for line-level Vietnamese handwriting recognition, using LoRA and the UIT_HWDB_line dataset.

> **Scope of the results:** This repository documents one limited experiment. The fine-tuned model produced a catastrophic repetitive-generation outlier on the test set. The result with that sample excluded is reported separately and must not be read as the model's score on all test samples.

## Tech Stack

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA%20Fine--Tuning-FF9D00)](https://huggingface.co/docs/peft)
[![Unsloth](https://img.shields.io/badge/Unsloth-Fine--Tuning-7B61FF)](https://unsloth.ai/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)

## Overview

This project studies whether adapting DeepSeek-OCR to Vietnamese handwritten text can improve character recognition. It compares the original model with a LoRA-fine-tuned version using Character Error Rate (CER) on a held-out test split.

The accompanying assignment requires dataset preparation, fine-tuning, independent testing, error analysis, and a research-style report. The submitted implementation uses line images from UIT_HWDB_line and performs OCR with the prompt `Free OCR.`. The report describes a Google Colab run; the dataset and model weights are not included in this repository.

## Key features

- Loads the `unsloth/DeepSeek-OCR` model using Unsloth's vision-model interface.
- Formats line images and Vietnamese transcriptions as image-and-text conversations.
- Applies LoRA to selected attention and MLP projections rather than updating all base-model parameters.
- Uses dynamic image processing for training and inference.
- Evaluates baseline and fine-tuned predictions using per-sample CER.
- Saves the fine-tuned LoRA adapter and tokenizer from the notebook.

## Model and fine-tuning approach

The report describes DeepSeek-OCR as an encoder-decoder model: a DeepEncoder processes document images and a DeepSeek-3B-MoE language decoder generates recognized text. The report gives the model's overall size as approximately 3.4 billion parameters. These are base-model details, not the number of trainable parameters in this experiment.

The notebook loads the model from the Unsloth model snapshot with `load_in_4bit=False` and attaches LoRA to:

`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.

The LoRA rank and alpha are both 16, dropout is 0, and bias is set to `none`. The report states that about 77.5 million parameters (2.27% of the approximately 3.4-billion-parameter model) were updated.

## Dataset

The report identifies the dataset as **UIT_HWDB_line**. Each example consists of a line-level `.jpg` image and its transcription in a `label.json` file. The report documents these split sizes:

| Split | Samples | Purpose |
|---|---:|---|
| Train | 3,379 | LoRA fine-tuning |
| Validation | 286 | Periodic validation during training |
| Test | 201 | Final baseline and fine-tuned evaluation |

The notebook expects a local dataset root containing `train_data`, `val_data`, and `test_data` directories. Each split directory contains folders with images and `label.json` files. It reads images as RGB with Pillow and strips surrounding whitespace from labels. The data collator applies image transforms and dynamic cropping; the notebook passes `image_size=640`, `base_size=1024`, and `crop_mode=True` for inference.

**The dataset is not included.** Obtain it from an authorized source, check its terms and license, and set the notebook's `ROOT` variable to your local copy. Do not redistribute data unless its license permits it.

## Repository structure

```text
.
├── README.md
├── Vietnamese_handwritten_ocr.ipynb
├── Assignment 02 - Fine-tuning DeepSeek-OCR with Vietnamese Dataset.pdf
└── report.pdf
```

The repository does not contain the UIT_HWDB_line data, base-model weights, or the saved LoRA adapter. The report and assignment PDF are included as project documentation.

## Installation and setup

The notebook was written for Google Colab and includes environment-specific installation logic. It pins `transformers==4.56.2` and `trl==0.22.2`; the other listed packages are not pinned. The CER evaluation imports `rapidfuzz`, although the notebook's installation cell does not explicitly install it.

Use a GPU environment compatible with Unsloth and the model. Install PyTorch and any CUDA-specific dependencies according to that environment; the commands below are not a guarantee of a complete, reproducible environment.

```bash
pip install unsloth
pip install transformers==4.56.2
pip install --no-deps trl==0.22.2
pip install jiwer rapidfuzz einops addict easydict
```

The notebook also uses packages supplied by or installed alongside the environment, including PyTorch, Pillow, NumPy, `datasets`, `huggingface_hub`, `peft`, `accelerate`, and `tqdm`. Its Colab-specific setup selects an `xformers` version based on the installed PyTorch version and installs additional dependencies. Consult the notebook's installation cell before using a different runtime.

In Colab, mount Google Drive as the notebook does, make the dataset available there, and update `ROOT` to the directory that contains the three split directories. The notebook downloads the base model snapshot from `unsloth/DeepSeek-OCR` into `deepseek_ocr`; access to the model repository and the storage required for the weights are prerequisites. Authentication may be needed depending on access permissions.

## Usage

The notebook is the runnable workflow. Execute its cells in order after adapting the dataset and output paths. It:

1. Downloads and loads the base model.
2. Loads the dataset splits and formats training and validation examples as conversations.
3. Evaluates the baseline on the test split.
4. Attaches LoRA adapters and trains for the configured number of steps.
5. Saves the adapter and tokenizer.
6. Runs inference and calculates CER for the fine-tuned model.

### Base-model inference

The notebook calls `model.infer` and reads the generated text from `result.mmd`:

```python
prompt = "<image>\nFree OCR. "
model.infer(
    tokenizer,
    prompt,
    image_file="/path/to/line.jpg",
    output_path="./ocr_output",
    image_size=640,
    base_size=1024,
    crop_mode=True,
    save_results=True,
)
```

Replace the example image path with a real image path. The notebook's model-loading cell uses `trust_remote_code=True`; only load model code from a source you trust.

### Fine-tuning and saving

The notebook's training cell uses Hugging Face `Trainer` and saves the adapter and tokenizer with:

```python
SAVE_PATH = "/path/to/deepseek_ocr_line_lora"
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
```

This saves the LoRA adapter, not a standalone copy of the full base model. The notebook contains a commented example for loading adapters, but it is not executed or validated as part of the reported experiment. Adapter reload should therefore be confirmed in the target environment before relying on it.

### CER evaluation

The notebook computes each sample's CER as Levenshtein edit distance divided by the number of reference characters, then reports the arithmetic mean and median across samples with non-empty predictions. The reported test runs had no empty predictions.

## Training configuration

| Setting | Value |
|---|---:|
| Training steps | 100 |
| Per-device training batch size | 2 |
| Gradient accumulation steps | 4 |
| Learning rate | 0.0002 |
| Warmup steps | 5 |
| Optimizer | `adamw_8bit` in the notebook |
| Weight decay | 0.001 |
| Learning-rate schedule | Linear |
| Evaluation and checkpoint interval | Every 50 steps |
| LoRA rank / alpha | 16 / 16 |
| LoRA dropout / bias | 0 / `none` |
| Image size / base size | 640 / 1024 |
| Crop mode | Enabled |
| Precision | FP16 or BF16, selected according to hardware support |

The notebook sets `max_steps=100`; this is a short step-limited run, **not evidence of a complete epoch**. The report and notebook metadata identify Google Colab with an NVIDIA T4 GPU for the documented run. Re-run results may differ with different software versions, hardware, data, or model weights.

## Evaluation and results

CER is reported as a percentage; lower is better. The report's baseline mean is computed over 201 test samples. The fine-tuned model's full-set mean includes all 201 samples, including the extreme repetitive-generation failure.

| Evaluation | Samples included | Mean CER | Median CER |
|---|---:|---:|---:|
| Base model | 201 | 32.56% | 26.47% |
| Fine-tuned model, all test samples | 201 | 50.99% | 17.19% |
| Fine-tuned model, excluding sample index 128 | 200 | 21.75% | 17.06% |

The fine-tuned model's sample at index 128 generated an unusually long repetitive output and had a CER of **5898.65%**. The report and notebook identify this as an anomalous generation. The full-set mean of 50.99% is the primary all-sample result; 21.75% is a supplementary outlier-excluded analysis, not a result over all 201 examples. Excluding a valid test failure is not appropriate for the main result, although showing the sensitivity analysis with clear disclosure is useful.

The arithmetic change from 32.56% to 21.75% is a reduction of **10.81 percentage points**, or **33.20% relative** to 32.56%. The report's stated **32.20%** relative reduction is inconsistent with those values. More importantly, this calculation compares a 201-sample baseline mean with a 200-sample fine-tuned mean. The sources do not provide a baseline mean on the same 200 examples, so this is not a matched-sample comparison. On all 201 examples, the fine-tuned mean is higher than the baseline mean because of the outlier.

The report lists validation losses of 0.6774 and 0.6155 at steps 50 and 100, respectively. It also provides qualitative examples and identifies improved recognition of some Vietnamese diacritics as a pattern, alongside remaining character and tone-mark errors. These findings are limited to the documented dataset and run; they do not establish generalization to other handwriting sources or production readiness.

## Limitations

- The experiment uses one dataset of Vietnamese handwritten line images; performance on printed text, tables, forms, or other handwriting datasets is not reported.
- Training is limited to 100 steps and the dataset subset described in the report.
- One extreme decoding failure substantially worsens the fine-tuned model's full-test mean CER.
- The notebook's paths are specific to Google Drive/Colab and require adaptation elsewhere.
- The dataset, model weights, and saved adapter are not distributed here; their access terms and availability must be confirmed.
- The notebook's dependency setup is partly environment-dependent, and it does not explicitly install `rapidfuzz`, which its CER implementation imports.
- The report describes validation folders as folders 121–130 under `train_data`, while the notebook reads a separate `val_data` directory. Confirm the actual split layout before reproducing the reported counts.
- The notebook's adapter-loading example is commented out and not validated in the reported workflow.

## Future improvements

- Evaluate the base and fine-tuned model on the exact same test examples and report matched-sample results alongside the complete test-set metrics.
- Investigate and mitigate repetitive generation with validated decoding limits and robustness checks; retain failures in primary evaluation.
- Add explicit checks for dataset paths, split sizes, and overlap, and document the exact split files used.
- Pin and test a compatible environment, including all directly imported dependencies.
- Validate adapter save-and-reload inference in a clean runtime.
- Expand evaluation to additional handwriting sources and report results by relevant data categories when those data are available.

## References

- Project assignment: *Fine-tuning DeepSeek-OCR with Vietnamese Dataset*, Introduction to Natural Language Processing, University of Science, VNU-HCM.
- Project report: *Fine-tuning DeepSeek-OCR with Vietnamese Dataset* (December 2025).
- DeepSeek-OCR model snapshot used by the notebook: [`unsloth/DeepSeek-OCR`](https://huggingface.co/unsloth/DeepSeek-OCR).
- The report's bibliography references the Unsloth DeepSeek-OCR fine-tuning guide and UIT-HWDB dataset (`nghiangh`), among other CER and OCR resources. Verify the dataset's current source and license before use or redistribution.

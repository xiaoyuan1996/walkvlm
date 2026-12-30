# WalkStream

> WalkStream has not yet been officially released. This directory contains only code for testing. You are welcome to use it, but we are not actively maintaining it at this stage.

WalkStream uses GRPO to train a walking reminder generation model and Online Triggered Prediction (OTP) to decide when to issue a reminder.

Run all commands from the repository root, `walkvlm/`. Replace each `/path/to/...` placeholder with a local file or directory.

## 1. Installation and command-line help

Use Linux with NVIDIA GPUs that support BF16, CUDA, and DeepSpeed. Create a Python 3.10.9 or later environment (for example, Python 3.11) and install PyTorch and FlashAttention 2 versions compatible with your CUDA setup. The reminder generation module's `setup.py` references the Transformers development branch.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
(cd WalkStream/src/reminder_generation && python -m pip install -e . math-verify)
```

View the command-line options for each entry point:

```bash
bash WalkStream/src/reminder_generation/run_grpo_query_gene.sh --help
(cd WalkStream/src/reminder_generation && python -m src.open_r1.grpo_query_gene --help)
python WalkStream/src/otp/train.py --help
python WalkStream/src/otp/inference.py --help
python WalkStream/src/otp/test.py --help
```

## 2. Download datasets and optional model weights

Download only the resources needed for your experiment:

| Resource | Command from the repository root | What the script does |
|---|---|---|
| [WAD](../wad_dataset/README.md) | `(cd wad_dataset && bash download_wad.sh)` | Extracts `wad_dataset.tar` and removes the archive after successful extraction. |
| [WRD](src/wrd_dataset/README.md) | `(cd WalkStream/src/wrd_dataset && bash download_wrd.sh)` | Downloads and extracts `WRD.zip` and `WRD_test.zip`, then removes both archives. |
| Optional VLM weights | `(cd WalkStream/src/checkpoint && bash download_checkpoint.sh)` | Downloads model weights and configuration files to `WalkStream/src/checkpoint/`. This does not include the `otp_model.pth` used below. |

The download scripts do not generate keywords, visual feature caches, or OTP `*_features.json` files. After extracting the datasets, locate the training annotations and their corresponding frames. Pass the actual paths rather than just the dataset name.

## 3. Train the reminder generation model with GRPO

**Use the full WRD V4 keyword annotations.** The repository includes the [original JSON, an archive that preserves its modification time, and verification instructions](src/wrd_dataset/README.md). Set `--image_root` to the WRD frame directory containing `<frame_path>/8.jpg` (or `.jpeg` or `.png`). The `annotated` mode uses only explicit keyword labels.

```bash
bash WalkStream/src/reminder_generation/run_grpo_query_gene.sh \
  --dataset_name WRD \
  --dataset_path ../wrd_dataset/annotations/train_v4_with_keywords.json \
  --image_root /path/to/frames \
  --keyword_source annotated
```

**Use WAD annotations.** The `annotated_or_text` mode prefers explicit labels and derives proxy keywords from the reminder text only when labels are missing. Point `--dataset_path` to the actual `train.json` location if it differs from the example. For original WAD keyword labels, use [`train_withkey.json`](../wad_dataset/train_withkey.json) with `--keyword_source annotated` instead.

```bash
bash WalkStream/src/reminder_generation/run_grpo_query_gene.sh \
  --dataset_path ../../../wad_dataset/train.json \
  --keyword_source annotated_or_text \
  --num_train_epochs 2 \
  --output_dir ../checkpoint/grpo_model
```

The launcher changes its working directory to `WalkStream/src/reminder_generation`. In arguments passed to the launcher, use `../../../wad_dataset` for WAD and `../wrd_dataset` for WRD. For WRD, set `--dataset_name WRD` and supply both the annotation file and frame directory; the dataset name alone does not change the input files. See the [reminder generation options and input formats](src/reminder_generation/README.md) and [WAD download and annotation guide](../wad_dataset/README.md).

## 4. Train the OTP classifier

Point `--data_dir` to a directory tree of prepared `*_features.json` files. Each record must contain `visual_features` and `label`. Raw videos, reminder annotations, and downloaded VLM weights are not substitutes for these feature files.

```bash
(cd WalkStream/src/otp && python train.py \
  --data_dir /path/to/otp_features \
  --output_path ../checkpoint/otp_model.pth \
  --epochs 4 --batch_size 8 --lr 1e-4)
```

## 5. Run frame-based inference and evaluation

```bash
(cd WalkStream/src/otp && python inference.py \
  --model_name_or_path /path/to/vlm_checkpoint \
  --classifier_checkpoint ../checkpoint/otp_model.pth \
  --image_paths /path/to/frame1.jpg /path/to/frame2.jpg /path/to/frame3.jpg)
```

Without `--classifier_checkpoint`, the model generates a reminder for the last frame. With a classifier, it generates a reminder only when the OTP prediction includes `C`. Use `--always_generate` to override this behavior.

```bash
(cd WalkStream/src/otp && python test.py \
  --model_name_or_path /path/to/vlm_checkpoint \
  --dataset_path /path/to/test.jsonl \
  --image_root /path/to/test_frames \
  --output_file ../../evaluation_report.json)
```

The evaluation reports ROUGE and keyword density. To enable external GPT scoring, provide `--gpt_appid`, `--gpt_appkey`, and `--gpt_source`.

# EAD Training and Evaluation

The Environment Awareness Discriminator (EAD) is the environment-awareness module of WalkVLM-LR. It takes per-frame features from the Qwen2-VL vision encoder, classifies the risk grade of the current scene, and decides whether to trigger the language model to generate a walking reminder.

| Label | Meaning |
|---|---|
| A | Low risk, no reminder needed |
| B | Medium risk |
| C | High risk, trigger signal |

Pretrained weights: <https://huggingface.co/xiaoyuan1996/WalkVLM-LR-EAD>

## 1. Files

| File | Description |
|---|---|
| `EAD.py` | Model definition `VisionDangerClassification` |
| `train_EAD.py` | Training script (DDP) |
| `eval_EAD.py` | Evaluation script |

## 2. Model architecture

`VisionDangerClassification(input_dim=1536, num_classes=3)`, 23,341,571 parameters in total:

1. `MultiScaleConv`: three parallel `Conv1d(1536 → 512)` layers with kernel sizes 3 / 5 / 7, concatenated into 1536-dimensional sequence features.
2. `nn.MultiheadAttention(embed_dim=1536, num_heads=8)` applied over the sequence dimension.
3. Mean pooling over the sequence, followed by fully connected layers `1536 → 1024 → 512 → 3`.

The input is a float32 feature tensor of shape `(batch, 646, 1536)`.

> `EAD.py` keeps module-level self-test code at the end: importing it runs one `32 × 646 × 1536` forward pass on CPU and prints `Total Loss`. This is expected.

## 3. Data and features

### 3.1 Data

Training uses the `human_annotated` part of [WalkTriggerDataset-v1](https://huggingface.co/datasets/xiaoyuan1996/WalkTriggerDataset-v1): 3,642 annotated frames from 20 videos, split by video (no video appears in more than one split).

| Split | Samples | Videos |
|---|---|---|
| train | 2,893 | 16 |
| validation | 346 | 2 |
| test | 403 | 2 |

### 3.2 Feature extraction

Features come from the vision tower of Qwen2-VL-2B-Instruct, following the same procedure as `WalkStream/src/otp/inference.py`:

1. Landscape images are rotated 90° first (`rotate(90, expand=True)`).
2. Every image is resized to `(544, 960)`.
3. Features are taken from `model.visual(hidden_states=pixel_values, grid_thw=...)`, which yields `(646, 1536)`.

Each sample is written as one JSON record:

```json
{"sample_id": "<source_id>_t000001000ms_C", "visual_features": [[...]], "label": "1s C"}
```

`label` has to contain two tokens, because `train_EAD.py` reads A/B/C with `label.split()[1]`. The output layout uses one sub-directory per video:

```text
<data_dir>/<video_id>/<video_id>_features.json
```

Features take about 14.6 MB per sample, roughly 53 GB for all 3,642 samples.

> The feature extraction script is not part of this repository yet.

## 4. Training

### 4.1 Command

```bash
cd WalkVLM-LR/EAD
torchrun --nproc_per_node=8 train_EAD.py \
  --data_dir /path/to/ead_features \
  --annotations /path/to/WalkTriggerDataset-v1/human_annotated/annotations.jsonl \
  --split train \
  --cache_path /path/to/ead_train_cache.pt \
  --output_path ead_model.pth \
  --epochs 60 --batch_size 16 --num_workers 4 --lr 1e-4
```

For a single GPU, change `--nproc_per_node` to 1.

### 4.2 Arguments

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | required | Directory containing `*_features.json` files |
| `--output_path` | `ead_model.pth` | Where the checkpoint is saved |
| `--annotations` | `None` | `annotations.jsonl`, required when filtering by split |
| `--split` | `None` | Train on this split only; without it, all samples under the directory are used |
| `--cache_path` | `None` | Cache the parsed features as a `.pt` file to avoid re-parsing the JSON |
| `--epochs` | 60 | |
| `--batch_size` | 16 | Batch size per GPU |
| `--num_workers` | 8 | |
| `--lr` | 1e-4 | Adam learning rate |
| `--input_dim` | 1536 | |
| `--label_smoothing` | 0.1 | |

### 4.3 Training configuration

| Item | Value |
|---|---|
| Loss | Cross-entropy + focal (alpha 0.25, gamma 2.0) + label smoothing (0.1) |
| Optimizer | Adam, lr 1e-4 |
| Epochs | 60 |
| Batch size | 16 per GPU × 8 GPUs (effective 128) |
| Parallelism | DDP with `DistributedSampler`, `set_epoch` called every epoch |
| Memory | About 5.4 GB per GPU |
| Speed | About 23 steps per epoch, about 4.5 s per epoch, about 4.5 minutes for 60 epochs |

With multiple GPUs, rank 0 parses the JSON and writes the feature cache while the other ranks wait at a barrier and then read it. Only rank 0 saves the checkpoint, which contains `model_state_dict`, `label_to_id`, and `config` (including `train_split`, `num_train_samples`, and `world_size`).

> The effective batch size of a multi-GPU run is 8 times that of a single GPU while the learning rate stays at 1e-4, so the two are not strictly comparable.

### 4.4 Changes to the original `train_EAD.py`

The original script left `data_dir` empty and saved no weights. The changes are:

- Added an argparse-based entry point.
- rank 0 saves the checkpoint and calls `destroy_process_group()` at the end.
- Added optional `--split` filtering. Without it the behaviour is unchanged (all samples under the directory are used); with it only that split is trained on, which avoids leaking the test split into training.
- Added `DistributedSampler`. The original implementation used DDP but had no sampler, so every rank iterated the full dataset and multi-GPU brought no speed-up.
- Added a zero-padding `collate_fn`, so batches can be formed when sequence lengths differ.
- The reported accuracy is `all_reduce`d across ranks and is therefore a global value; the progress bar is printed on rank 0 only.

## 5. Evaluation

### 5.1 Command

```bash
cd WalkVLM-LR/EAD
python eval_EAD.py \
  --checkpoint ead_model.pth \
  --data_dir /path/to/ead_features \
  --split test \
  --annotations /path/to/WalkTriggerDataset-v1/human_annotated/annotations.jsonl \
  --output_file eval_test.json
```

Without `--split`, all samples under `data_dir` are evaluated.

### 5.2 Metrics

- Accuracy
- Macro F1
- Per-class precision / recall / F1 / support
- Confusion matrix (rows = ground truth, columns = prediction)
- **TRF**: the binary F1 of class C treated as the trigger signal and everything else as non-trigger, corresponding to the paper's Temporal Redundancy F1-Score

### 5.3 Results

Overall metrics (8-GPU training, last-epoch checkpoint):

| Split | Accuracy | Macro F1 | TRF |
|---|---|---|---|
| validation (346) | 69.94% | 0.5285 | 0.7740 |
| test (403) | 59.31% | 0.4792 | 0.6559 |

Per-class metrics on test:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| A | 0.7255 | 0.6000 | 0.6568 | 185 |
| B | 0.1538 | 0.1053 | 0.1250 | 57 |
| C | 0.5782 | 0.7578 | 0.6559 | 161 |

Confusion matrix on test:

```text
        A      B      C
  A    111     19     55
  B     17      6     34
  C     25     14    122
```

Confusion matrix on validation:

```text
        A      B      C
  A    127      4     19
  B     34      2     12
  C     31      4    113
```

Single-GPU baseline (same configuration, `--nproc_per_node=1`, effective batch 16):

| Split | Accuracy | Macro F1 | TRF |
|---|---|---|---|
| validation (346) | 68.79% | 0.5077 | 0.7534 |
| test (403) | 58.56% | 0.4445 | 0.6455 |

## 6. Pretrained weights

The weights are hosted on Hugging Face: <https://huggingface.co/xiaoyuan1996/WalkVLM-LR-EAD>

| File | Description |
|---|---|
| `ead_model.pth` | Checkpoint, about 93 MB |
| `EAD.py` | Model definition, identical to this directory |
| `README.md` | Model card |

The weight file is not committed to this repository; download it on demand:

```bash
from huggingface_hub import snapshot_download

snapshot_download("xiaoyuan1996/WalkVLM-LR-EAD", local_dir="WalkVLM-LR/EAD/weights")
```

Loading:

```python
import torch
from EAD import VisionDangerClassification

ckpt = torch.load("weights/ead_model.pth", map_location="cpu", weights_only=True)
model = VisionDangerClassification(input_dim=ckpt["config"]["input_dim"], num_classes=3)
state = {k[7:] if k.startswith("module.") else k: v
         for k, v in ckpt["model_state_dict"].items()}
model.load_state_dict(state)
model.eval()

with torch.no_grad():
    logits = model(features)          # features: (batch, 646, 1536) float32
    pred = logits.argmax(dim=1)       # 0 = A, 1 = B, 2 = C
```

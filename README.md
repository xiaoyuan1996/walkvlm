<p align="center">
  <img src="figures/walkvlm_logo.png" alt="WalkVLM" width="40%">
</p>

<p align="center">
  <a href="https://huggingface.co/collections/xiaoyuan1996/walkvlm"><img src="https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface&logoColor=white" alt="WalkVLM collection on Hugging Face"></a>&nbsp;
  <a href="https://arxiv.org/abs/2412.20903"><img src="https://img.shields.io/badge/arXiv-WalkVLM-b31b1b?logo=arxiv&logoColor=white" alt="WalkVLM paper (arXiv:2412.20903)"></a>&nbsp;
  <a href="https://arxiv.org/abs/2508.16070"><img src="https://img.shields.io/badge/arXiv-WalkVLM--LR-b31b1b?logo=arxiv&logoColor=white" alt="WalkVLM-LR paper (arXiv:2508.16070)"></a>
</p>

<p align="center"><strong>Walking reminders for people who are blind or have low vision</strong></p>

<p align="center">
  <a href="#method--dataset">Method &amp; Dataset</a> ·
  <a href="#-examples">Examples</a> ·
  <a href="#released-resources">Released resources</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#-code-structure">Code structure</a> ·
  <a href="#-citation">Citation</a>
</p>

## Method & Dataset

### Dataset

The WAD dataset ([WalkAwareDataset](https://huggingface.co/datasets/xiaoyuan1996/WalkAwareDataset)) pairs walking videos with reminders for people who are blind or have low vision, covering 12k video–annotation pairs whose sources span different regions. The keyword-annotated training split used by WalkVLM-LR contains 10,146 records, of which 8,581 are navigation reminders carrying `keywords` and 1,565 are QA records. The frames are downloaded separately and take about 129 GB.

<div align="center">
  <img src="figures/img1.png" alt="Visualization results of the WAD dataset by region" width="85%">
  <div style="width:85%; text-align:justify; margin-top:6px;">
    <b>Fig. 1 —</b> Visualization results of the WAD dataset sorted by region. The WAD dataset has a wide range of sources, and the categories shown are randomly sampled from the dataset. The pie chart in the lower-left corner shows the proportion of video length from different regions.
  </div>
</div>

### Method

WalkVLM-LR reduces two kinds of redundancy:

| Redundancy | Reduced by | Mechanism |
|---|---|---|
| Within a reminder | GRPO rewards | Simplicity, fluency, accuracy and keyword rewards discourage unnecessary words |
| Across reminders | EAD | Decides when a reminder is needed, so the same situation is not announced repeatedly |

A shared visual encoder extracts features from the video stream. The EAD reads those per-frame features, grades the scene risk as low, medium or high, and treats high risk as the trigger signal; only then does the language model generate a concise reminder. Training runs SFT on the keyword-annotated reminders first and GRPO with the four rewards afterwards. Evaluation uses the 1,007 keyword-annotated `test_alter` reminders and reports ROUGE-1/2/L and CLIP-based keyword density; the released checkpoint reaches 0.44739, 0.30226, 0.40628 and 0.60364 respectively.

<div align="center">
  <img src="figures/img2.png" alt="WalkVLM-LR architecture showing visual encoding, risk assessment, and on-demand reminder generation" width="85%">
  <div style="width:85%; text-align:justify; margin-top:6px;">
    <b>Fig. 2 —</b> Overview of <i>WalkVLM-LR</i>. A shared visual encoder extracts features from the video stream. The Environment Awareness Discriminator (EAD) uses these features to assess scene risk and decide when a reminder is needed. When triggered, the language model generates a concise walking reminder.
  </div>
</div>

## 🧪 Examples

The repository ships ready-to-inspect examples, so the data format and the reported outputs can be checked before downloading the 129 GB of frames or any weights.

### Reminder annotations

[`wad_dataset/train_withkey.json`](wad_dataset/train_withkey.json) holds 10,146 records: 8,581 navigation reminders with `keywords` and 1,565 QA records. [`WalkVLM-LR/eval/metrics/test_alter_withkey.json`](WalkVLM-LR/eval/metrics/test_alter_withkey.json) holds the 1,007 keyword-annotated test reminders. Both use the same fields, and every record also carries `video`, `frame_path`, `summary` and `traffic_flow_rating`. Four records, with the reminder text and keywords copied verbatim:

| Source | Weather / Area | Danger | Reminder (`alter`) | `keywords` |
|---|---|---|---|---|
| train | Sunny / Pedestrian Path | High | ahead there are pedestrians gathering in the middle of the road. please slow down and avoid the pedestrians towards 1 o'clock. | pedestrians, gathering, road, slow down, avoid, pedestrians, 1 o'clock |
| train | Sunny / Other | Mid | There are stairs in front, be careful and walk slowly. | stairs, careful, walk, slowly |
| test | Night / Pedestrian Path | High | at 11 o'clock direction, there are horizontal passing vehicles. | 11 o'clock, direction, horizontal, passing, vehicles |
| test | Sunny / Busy Street | High | at one o'clock direction, there are pedestrians taking pictures. beware of avoiding them. | one o'clock direction, pedestrians, taking pictures, beware, avoiding |

### QA annotations

The 1,565 records without `alter` carry a `QA` object instead, for example:

```json
{
  "frame_path": "QA20240918-youtube_short_cae03bdf74b8e64b936193787fdd79c6_2m24s.frame",
  "weather_condition": "Overcast",
  "area_type": "Corridor",
  "danger_level": "Low",
  "traffic_flow_rating": "Low",
  "summary": "in front are natural landscapes made of stones, there are beautiful flower bushes and a golden buddha statue for the peddlers, at 1 o'clock there is a golden pagoda, at 11 o'clock there is a road which is a red upward - going staircase and there are lush trees.",
  "QA": {
    "Q": "describe the current scene. which direction is the main route?",
    "A": "under the stairs, at 11 o'clock on the left is the red stair step. about five steps ahead are the statue and the stone. at 1 o'clock on the right is the elephant statue. the main route is deviated towards 11 o'clock."
  }
}
```

### EAD input records

EAD training reads one JSON record per frame, where `visual_features` has shape `[tokens, 1536]` and `label` needs two tokens because the grade is read from the second one:

```json
{"sample_id": "<source_id>_t000001000ms_C", "visual_features": [[...]], "label": "1s C"}
```

| Label | Meaning |
|---|---|
| A | Low risk, no reminder needed |
| B | Medium risk |
| C | High risk, trigger signal |

See the [EAD guide](./WalkVLM-LR/EAD/README.md) for the feature extraction procedure and the directory layout `<data_dir>/<video_id>/<video_id>_features.json`.

### Reported metric outputs

The evaluation scripts write one JSON object per metric. These are the released checkpoint's results on the 1,007 `test_alter` reminders:

```json
{"rouge1": 0.44739, "rouge2": 0.30226, "rougeL": 0.40628, "scored": 1007, "skipped": {"missing_prediction": 0, "missing_reference": 0}}
{"keyword_density": 0.60364, "threshold": 0.9, "scored": 1007, "skipped": {"missing_keywords": 0, "missing_prediction": 0}}
```

## Released resources

Everything released for this project is collected at <https://huggingface.co/collections/xiaoyuan1996/walkvlm>.

| Resource | Type | Description |
|---|---|---|
| 🤖 [WalkVLM-LR-qwen2vl-based](https://huggingface.co/xiaoyuan1996/WalkVLM-LR-qwen2vl-based) | Model | Qwen2-VL-2B after SFT and normalized GRPO (about 4.4 GB) |
| 🤖 [WalkVLM-LR-EAD](https://huggingface.co/xiaoyuan1996/WalkVLM-LR-EAD) | Model | Environment Awareness Discriminator checkpoint (about 93 MB) |
| 🗂️ [WalkAwareDataset](https://huggingface.co/datasets/xiaoyuan1996/WalkAwareDataset) | Dataset | WAD: 12k video–annotation pairs |
| 🗂️ [WalkingReminderDataset](https://huggingface.co/datasets/xiaoyuan1996/WalkingReminderDataset) | Dataset | Walking reminder annotations |
| 🗂️ [WalkingTriggerAndReminderDataset](https://huggingface.co/datasets/xiaoyuan1996/WalkingTriggerAndReminderDataset) | Dataset | Trigger grades and reminders, English and Chinese annotations |
| 🗂️ [WalkTriggerDataset-v1](https://huggingface.co/datasets/xiaoyuan1996/WalkTriggerDataset-v1) | Dataset | Human-annotated trigger grades (3,642 frames from 20 videos) plus a model-annotated Chinese set |
| 📄 [WalkVLM (arXiv 2412.20903)](https://huggingface.co/papers/2412.20903) | Paper | Aid Visually Impaired People Walking by Vision Language Model |
| 📄 [Less Redundancy (arXiv 2508.16070)](https://huggingface.co/papers/2508.16070) | Paper | Less Redundancy: Boosting Practicality of Vision Language Model in Walking Assistants |

## Quick Start

### Validate the published annotations

With Python 3, validate the published training annotations and run the reward tests. These commands do not require downloading the WAD videos, model weights, or a GPU.

```bash
git clone https://github.com/xiaoyuan1996/walkvlm.git
cd walkvlm
python3 WalkVLM-LR/checks/check_keywords.py wad_dataset/train_withkey.json
python3 WalkVLM-LR/checks/test_keyword_contract.py
```

The annotation check reports 8,581 reminders with explicit keywords.

### Train and evaluate

| Task | Guide |
|---|---|
| SFT, GRPO training, reward definitions, released checkpoint | [WalkVLM-LR guide](./WalkVLM-LR/README.md) |
| Inference, ROUGE and keyword-density evaluation | [Evaluation guide](./WalkVLM-LR/eval/README.md) |
| EAD feature extraction, training and evaluation | [EAD guide](./WalkVLM-LR/EAD/README.md) |

## 📂 Code structure

```text
.
├── wad_dataset                  # WAD download script and keyword-annotated training split
├── WalkVLM-LR                   # Reminder redundancy reduction (maintained)
│   ├── sft_train.py             # SFT stage that precedes GRPO
│   ├── checkpoint/              # download_checkpoint.sh for Qwen2-VL-2B-Instruct, CLIP and GPT-2
│   ├── vlm_grpo_template/       # GRPO rewards, trainer and launchers (Apache-2.0)
│   ├── eval/                    # Inference, ROUGE and CLIP keyword-density evaluation
│   ├── checks/                  # Annotation validation and regression tests
│   ├── EAD/                     # Environment Awareness Discriminator
│   │   ├── EAD.py               # Model definition
│   │   ├── train_EAD.py         # Training script (DDP)
│   │   ├── eval_EAD.py          # Evaluation script
│   │   └── README.md            # Training and evaluation guide
│   └── inference.py             # Archived entrypoint, prints a notice and exits
└── figures/                     # Figures used in this README
```

## 📖 Citation

If you find this repository useful, please cite:

```text
Z. Yuan et al., "WalkVLM: Aid Visually Impaired People Walking by Vision Language Model," arXiv preprint arXiv:2412.20903, Dec. 30, 2024.

Li, C., Yuan, Z., Bi, H., Jia, Z., & Zhang, J. (2026, May). Less Redundancy: Boosting Practicality of Vision Language Model in Walking Assistants. In ICASSP 2026-2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) (pp. 8387-8391). IEEE.
```

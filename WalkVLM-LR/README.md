# WalkVLM-LR: Reducing Redundancy in Walking Assistance

[Paper (ICASSP 2026)](https://doi.org/10.1109/ICASSP55912.2026.11464758) · [Preprint](https://arxiv.org/abs/2508.16070)

WalkVLM-LR addresses two kinds of redundancy: GRPO rewards for simplicity, fluency, keyword density, and accuracy reduce unnecessary information **within a reminder**, while an Environment Awareness Discriminator (EAD) decides **when to issue a reminder**, reducing repeated announcements.

## 1. Download the data

Run the commands from the repository root. To obtain WAD frames, choose one of the two methods in the [WAD download guide](../wad_dataset/README.md):

```bash
hf download xiaoyuan1996/WalkAwareDataset --repo-type dataset --local-dir ./wad_dataset_hf
```

```bash
bash wad_dataset/download_wad.sh
```

The repository includes the [keyword-annotated training split](../wad_dataset/train_withkey.json): 10,146 records, including 8,581 navigation reminders with `keywords`. Use this file in place of `train.json` for keyword supervision; no merge is needed. `frame_path` identifies the frame directory, `alter` holds the reminder text, and `keywords` lists labels such as `"traffic light"` and `"left"`. You can skip the WAD download if you only want to run the checks below.

## 2. Set up the environment

The annotation checker and reward tests need only Python 3. For GRPO on Linux, create a fresh virtual environment with Python 3.10 rather than relying on the system `python3`, which may be Python 3.13. If `/usr/bin/python3.10 -m venv` fails because `ensurepip` is unavailable, install the matching `venv` package on Ubuntu systems that provide it, then retry:

```bash
sudo apt-get install python3.10-venv
```

Use the CUDA 11.8 PyTorch wheel (`cu118`) on the setup with NVIDIA driver `525.105.17` rather than `cu126`. Install the remaining dependencies separately; `protobuf` is needed for GPT-2 tokenizer loading in this setup.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.6.0+cu118' --index-url https://download.pytorch.org/whl/cu118
python -m pip install 'transformers==4.49.0' 'trl==0.14.0' \
  'accelerate==1.2.1' 'datasets==3.2.0' 'pillow==11.3.0' protobuf
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

The last command should report `2.6.0+cu118`, `11.8`, and `True` on a GPU training host with CUDA available.

## 3. SFT training (recommended before GRPO)

Supervised fine-tuning initializes Qwen2-VL-2B-Instruct on the WAD navigation reminders before GRPO. The SFT script uses the same prompt, frame index (`8.jpg`), image resize limits, and 8,578 usable reminders as GRPO, and masks the prompt tokens so the loss is computed on the reminder text only.

```bash
frames=wad_dataset_hf/src_data
ACCELERATE_CONFIG=WalkVLM-LR/vlm_grpo_template/configs/ddp.yaml \
  bash WalkVLM-LR/vlm_grpo_template/run_sft.sh \
  --image_root "$frames" --output_dir outputs/walkvlm-lr-sft --bf16
```

`sft_train.py` accepts `--model_name_or_path` (default `Qwen/Qwen2-VL-2B-Instruct` or a local directory), `--learning_rate` (default `1e-5`), `--gradient_accumulation_steps` (default `4`), `--max_steps` for a short smoke run, and the same `--max_pixels` / `--min_pixels` limits as GRPO. On 8×A100 it completes one epoch (268 optimizer steps) in about 10 minutes; the resulting checkpoint can be passed directly to `--model_name_or_path` for GRPO.

## 4. Launch GRPO training

From the repository root, select the WAD frame directory. Use `wad_dataset_hf/src_data` for the Hugging Face download or `wad_dataset/src_data` for the download script if it extracted the frames there. Each reminder needs `<frame_path>/8.jpg` (also accepts `.jpeg` and `.png`). Both WAD downloads lack the required frame for three records (lines 950, 2467, and 7556 of `train_withkey.json`). Use `--skip_missing_frames` for both the preflight and training:

```bash
launcher=WalkVLM-LR/vlm_grpo_template/run_grpo_query_gene.sh
frames=wad_dataset_hf/src_data
bash "$launcher" --check_data --image_root "$frames" --skip_missing_frames
bash "$launcher" --image_root "$frames" --skip_missing_frames \
  --model_name_or_path outputs/walkvlm-lr-sft \
  --reward_version v2 --reward_weights 0.3,0.1,0.5,0.1 \
  --output_dir outputs/walkvlm-lr-sft-grpo --bf16 --gradient_checkpointing
```

To reproduce the paper's original unnormalized rewards with equal weights, omit `--reward_version v2 --reward_weights ...` (the default is `--reward_version v1`).

For the full WAD training split, the preflight should report these counts. If `missing_frame` is higher than `3`, check the frame root and download completeness before training.

```json
{"train": {"reminders": 8578, "without_reminder": 1565, "missing_frame": 3}, "eval": null}
```

`--bf16` requires BF16-capable hardware. The launcher defaults to `wad_dataset/train_withkey.json` and downloads Qwen2-VL-2B-Instruct, GPT-2, and CLIP weights if not cached. You can pass local model directories with `--model_name_or_path`, `--ppl_model`, and `--text_encoder`. The trainer uses one prompt per device and defaults to four completions per prompt. For a short run, add `--max_steps 1 --max_train_samples 1 --num_generations 2`. To run multi-GPU training, set `ACCELERATE_CONFIG` to a configuration matching your GPU count. The four reward values are summed with `--reward_weights` (order: simplicity,fluency,accuracy,keywords) before group normalization; with `--reward_version v2` the default weights are `0.3,0.1,0.5,0.1`, while `v1` keeps equal weights.

Evaluation is optional: pass a separately keyword-annotated WAD split with `--eval_dataset_path` and, if needed, `--eval_image_root`. The script skips QA records, rejects missing reminder labels, and reports missing frame paths unless you explicitly opt into `--skip_missing_frames`. Use `bash "$launcher" --help` for all options.

## Evaluation

The `eval/` folder contains inference, ROUGE, and CLIP-based Keyword Density scripts, together with the keyword-annotated test split (`eval/metrics/test_alter_withkey.json`, 1,007 reminders). See [eval/README.md](eval/README.md) for the full pipeline:

```bash
bash WalkVLM-LR/eval/run_eval_pipeline.sh outputs/walkvlm-lr-sft-grpo eval/test_outputs
```

### Testing the released SFT + normalized-GRPO checkpoint

The Qwen2-VL-2B checkpoint trained with SFT followed by normalized GRPO (`--reward_version v2 --reward_weights 0.3,0.1,0.5,0.1`) is available on Hugging Face: <https://huggingface.co/xiaoyuan1996/WalkVLM-LR-qwen2vl-based>.

```bash
# Download the released checkpoint (about 4.4 GB)
hf download xiaoyuan1996/WalkVLM-LR-qwen2vl-based --local-dir WalkVLM-LR/checkpoint/walkvlm-lr-qwen2vl

# Run inference on the 1,007 test_alter reminders, then ROUGE + Keyword Density
bash WalkVLM-LR/eval/run_eval_pipeline.sh \
  WalkVLM-LR/checkpoint/walkvlm-lr-qwen2vl \
  eval/released_checkpoint
```

The results are written to `eval/released_checkpoint/rouge.json` and `eval/released_checkpoint/keyword_density.json`. On `test_alter.json` (1,007 samples) the released checkpoint scores:

| Metric | Score |
|---|---|
| ROUGE-1 (F1) | 0.44739 |
| ROUGE-2 (F1) | 0.30226 |
| ROUGE-L (F1) | 0.40628 |
| Keyword Density (CLIP cosine ≥ 0.9) | 0.60364 |

You can also pass the same directory to GRPO with `--model_name_or_path WalkVLM-LR/checkpoint/walkvlm-lr-qwen2vl` for further training.

## Offline checks and EAD

```bash
python3 WalkVLM-LR/checks/check_keywords.py wad_dataset/train_withkey.json
python3 WalkVLM-LR/checks/test_keyword_contract.py
```

The checker should report `"by_source": {"keywords": 8581}`. With PyTorch installed, run a forward-pass and loss check on synthetic features (not inference on WAD frames):

```bash
python3 WalkVLM-LR/EAD/EAD.py
```

To start [EAD training](EAD/train_EAD.py), use a CUDA-enabled PyTorch build with NCCL and install `numpy`, `scikit-learn`, and `tqdm`. Pass `--data_dir` with the directory containing `<video-folder>/<video-folder>_features.json` files. Each record needs a `visual_features` array of shape `[tokens, 1536]` and a `label` whose second whitespace-separated field is `A`, `B`, or `C`. Batches are zero-padded to the longest sequence, so records may differ in length; the features used for the released checkpoint all have 646 tokens. The WAD frames and keyword annotations are not substitutes for these features. With those inputs prepared, launch on one GPU with:

```bash
torchrun --standalone --nproc-per-node=1 WalkVLM-LR/EAD/train_EAD.py \
  --data_dir /path/to/ead_features \
  --output_path ead_model.pth
```

`--data_dir` is required, and rank 0 writes the checkpoint to `--output_path` (default `ead_model.pth`). For multi-GPU runs, raise `--nproc-per-node`: the loader is sharded with `DistributedSampler`, so each rank processes its own share of the samples. Add `--annotations` together with `--split train` to train on a single split, and `--cache_path` to cache the parsed features as a `.pt` file so that later runs skip JSON parsing. Run `python WalkVLM-LR/EAD/train_EAD.py --help` for all options.

To evaluate a checkpoint, use [eval_EAD.py](EAD/eval_EAD.py), which reports accuracy, macro F1, per-class precision/recall/F1, the confusion matrix, and TRF (the binary F1 of class C treated as the trigger signal):

```bash
python WalkVLM-LR/EAD/eval_EAD.py \
  --checkpoint ead_model.pth \
  --data_dir /path/to/ead_features \
  --split test \
  --annotations /path/to/annotations.jsonl
```

See [EAD/README.md](EAD/README.md) for the feature extraction procedure, the training configuration, and the reported metrics. A checkpoint trained on the human-annotated `train` split of [WalkTriggerDataset-v1](https://huggingface.co/datasets/xiaoyuan1996/WalkTriggerDataset-v1) is available at <https://huggingface.co/xiaoyuan1996/WalkVLM-LR-EAD>.

## GRPO rewards

The launcher registers all four [reward callbacks](vlm_grpo_template/src/open_r1/grpo_query_gene.py). The [reward alignment helpers](vlm_grpo_template/src/open_r1/reward_inputs.py) supply the reference reminder and the complete keyword list for every completion.

| Reward | Calculation |
|---|---|
| Simplicity (Eq. 1) | `r_max - ((L - L0) / L0)^2`, with no lower clipping. The defaults are `L0=20` words and `r_max=1`. |
| Fluency (Eqs. 2–4) | `D_n / (D_n + PPL)`. The causal model's summed negative log-likelihood is divided by the generated word count before exponentiation. `D_n` uses one n-gram order, configurable with `--ngram_order` (default `1`). |
| Accuracy (Eqs. 5–7) | Text-embedding cosine similarity plus strict position-wise word accuracy. The strict term is divided by the number of generated words; generated words past the reference end do not match. |
| Keywords (Eq. 8) | Sum synonym occurrence counts for each distinct reference keyword and divide by the number of reference keywords. Repeated occurrences count, and each completion is scored against all of its own reference phrases. |

CLIP provides the text embeddings and approximates synonym matching: exact phrases match directly, and other candidate phrases are matched by cosine similarity (`--keyword_threshold`, default `0.9`). The n-gram order and synonym matcher are implementation choices where the paper does not specify an exact setting.

### Normalized reward variant (`--reward_version v2`)

`--reward_version v2` maps all four rewards to `[0, 1]` and applies explicit `--reward_weights`:

| Reward | v2 Calculation |
|---|---|
| Simplicity | `clamp(1 - ((L - L0) / L0)^2, 0, 1)` |
| Fluency | `(0.7·D1 + 0.3·D2) · (0.9·sigmoid(-1e-4·PPL) + 0.1)` |
| Accuracy | `0.5 · (clamp(cosine, 0, 1) + strict word accuracy)` |
| Keywords | `clamp(coverage - 0.1 · max(0, total_hits - #keywords), 0, 1)`, where coverage counts matched distinct reference phrases and extra occurrences are penalized as in the original release |

The GRPO template is [Apache-2.0 licensed](vlm_grpo_template/LICENSE). See the respective sources for the licenses of datasets and third-party weights.

## Citation

```bibtex
@inproceedings{li2026walkvlmlr,
  author    = {Chongyang Li and Zhiqiang Yuan and Hanbo Bi and Zexi Jia and Jinchao Zhang},
  title     = {Less Redundancy: Boosting Practicality of Vision Language Model in Walking Assistants},
  booktitle = {2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2026},
  pages     = {8387--8391},
  doi       = {10.1109/ICASSP55912.2026.11464758}
}
```
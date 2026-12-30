# WalkStream Reminder Generation

This module uses GRPO to train a model that generates walking reminders. Run the commands below from the repository root (`walkvlm/`). The launcher, `run_grpo_query_gene.sh`, changes into `WalkStream/src/reminder_generation` before starting training, so **relative paths passed to the launcher are resolved from that directory**, not from the calling shell's working directory.

## Check the Training Entry Point

```bash
bash WalkStream/src/reminder_generation/run_grpo_query_gene.sh --help
```

This command prints the launcher's help without checking the data, Python training dependencies, or GPUs. After setting up Linux, CUDA, and DeepSpeed as described in the [WalkStream setup guide](../../README.md), run the command below to load the training module and list the TRL arguments:

```bash
(cd WalkStream/src/reminder_generation && python -m src.open_r1.grpo_query_gene --help)
```

The launcher uses Accelerate to run `src.open_r1.grpo_query_gene` as a Python module rather than executing the `.py` file directly, so imports within the `src.open_r1` package resolve correctly.

## Inputs: Annotations, Frames, and Keywords

- `--dataset_path` points to a training annotation file (JSON or JSONL) or a directory containing annotations. When given a directory, the launcher searches for matching training filenames. If several variants are present, pass the **file path** explicitly to select the intended one.
- Each sample needs `frame_path` and non-empty reminder text (`reminder`, or one of the supported alternatives: `alter`, `answer`, or `caption`). Set `--image_root` to the root of the frame directories. Each sample must have `8.jpg`, `8.jpeg`, or `8.png` in its `<frame_path>` directory.
- With the default `--keyword_source annotated`, the `keywords` reward requires explicit keyword annotations. Use a list of strings such as `"keywords": ["crosswalk", "traffic light"]`. A multiword phrase such as `traffic light` is a single label.
- `--keyword_source annotated_or_text` uses explicit annotations when available and derives proxy keywords from the reference text using rules only when annotations are missing. This fallback does not reproduce the original keyword supervision. The original WAD keyword annotations are available in [`train_withkey.json`](../../../wad_dataset/train_withkey.json).
- Training looks for `cache_qwen2vl.pt` alongside each frame and uses a random tensor when the cache is missing. Use `--cache_filename` to change the filename or `--disable_cache` to skip loading cache files. Random cache tensors are not equivalent to the visual features used in the original experiments.

## Training Commands

**WRD V4 with explicit keyword annotations.** The repository includes [97,894 training records with keyword annotations](../wrd_dataset/README.md). Replace `--image_root` with the root of your WRD frame directories:

```bash
bash WalkStream/src/reminder_generation/run_grpo_query_gene.sh \
  --dataset_name WRD \
  --dataset_path ../wrd_dataset/annotations/train_v4_with_keywords.json \
  --image_root /path/to/frames \
  --keyword_source annotated
```

**Public WAD with text-derived keywords.** After downloading and extracting the annotations and frames using the [WAD download guide](../../../wad_dataset/README.md), opt in to text-derived keywords if your annotations do not include explicit labels:

```bash
bash WalkStream/src/reminder_generation/run_grpo_query_gene.sh \
  --dataset_path ../../../wad_dataset \
  --keyword_source annotated_or_text \
  --num_train_epochs 2 \
  --output_dir ../checkpoint/grpo_model
```

The [WRD](../wrd_dataset/README.md) download directory is `../wrd_dataset`, not `../../../wad_dataset`. For WRD training, pass `--dataset_name WRD` together with the annotation path (`--dataset_path`) and the frame root (`--image_root`). The TRL `--dataset_name` argument does **not** select a local file or fill in missing fields.

## Runtime Settings

- The launcher defaults to `Qwen/Qwen2-VL-2B-Instruct` and writes outputs to `../checkpoint/grpo_model`. Use `--num_train_epochs` to set the number of training epochs and `--output_dir` to change the output directory. There are no SFT/GRPO data-ratio flags or separate checkpoint output flag.
- The defaults are `configs/zero2.yaml` (eight processes on one machine, using `bf16`), `flash_attention_2`, and one sample per device. Install a version of FlashAttention 2 compatible with your hardware. If you use a different number of GPUs, update both the process count in the config selected by `ACCELERATE_CONFIG` and the device list in `CUDA_VISIBLE_DEVICES`. External experiment tracking is disabled by default. To use W&B, install and configure it, then pass `--report_to wandb`.
- Evaluation during training is off by default (`--eval_strategy no`). If enabled, specify the validation annotations with `--dataset_val_path` and the validation frame root with `--eval_image_root`.
- The default reward models are `gpt2` and `openai/clip-vit-base-patch32`. Set `WALKSTREAM_GPT2_MODEL` and `WALKSTREAM_CLIP_MODEL` to use local weights.

## GRPO Rewards

By default, training sums four equally weighted rewards corresponding to Equations (1)–(8) in the WalkVLM-LR paper:

| Reward | Calculation | Default arguments |
| --- | --- | --- |
| `simplicity` | `r_max - ((L - L0) / L0)^2`, where `L` is the whitespace-delimited word count and `L0` is the target. Shorter and longer outputs are both penalized; negative scores are not clipped. | `--target_words 20`, `--simplicity_max_reward 1.0` |
| `fluency` | `D_n / (D_n + PPL)`, where `D_n` is the fraction of distinct n-grams. PPL is the exponential of the causal language model's total negative log-likelihood divided by the number of generated words. At fixed diversity, higher PPL gives a lower reward. | `--ngram_order 1` |
| `accuracy` | Text embedding cosine similarity plus the fraction of generated words that match the reference at the same position. Words beyond the end of the reference count as mismatches. | — |
| `keywords` | For each completion, use its sample's full keyword list. Count occurrences of each reference phrase and its synonyms, including repeats, and divide by the number of distinct reference phrases. CLIP cosine similarity approximates synonym matching; phrases with different numeric tokens do not match. | `--keyword_threshold 0.9` |

Use `--reward_funcs` to choose the rewards. `sematic` remains an alias for `accuracy`; specifying both counts the reward only once. Use `exact_match` for symbolic verification or exact answer matching.

# WAD dataset

Choose either download method. Run the commands from the repository root.

## Option 1: Hugging Face

Download individual files from [🤗 Hugging Face](https://huggingface.co/datasets/xiaoyuan1996/WalkAwareDataset/tree/main), or download the full dataset with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
hf download xiaoyuan1996/WalkAwareDataset --repo-type dataset --local-dir ./wad_dataset_hf
```

## Option 2: Download script

Requires `curl` or `wget` and `tar`. The archive is approximately 129 GB; allow space for both the archive and the extracted data.

```bash
bash wad_dataset/download_wad.sh
```

The script downloads and extracts the archive into `wad_dataset/`, then removes the archive after successful extraction. If the download is interrupted, rerun the same command to resume it.

## WalkVLM-LR keyword annotations

[`train_withkey.json`](./train_withkey.json) is the original WAD training split with keyword annotations used by WalkVLM-LR. It is included in this repository separately from the two WAD downloads. It contains 10,146 JSON Lines records: 8,581 navigation reminders with `keywords` and 1,565 QA records without that field.

For keyword-supervised training, use this file instead of `train.json` and keep the downloaded frame data. No merge is needed. To validate the annotations without downloading the frames, run:

```bash
python3 WalkVLM-LR/checks/check_keywords.py wad_dataset/train_withkey.json
```

# WalkVLM-LR GRPO

- `run_sft.sh` launches supervised fine-tuning (`WalkVLM-LR/sft_train.py`) on the WAD navigation reminders.
- `run_grpo_query_gene.sh` launches navigation reminder training with the four WalkVLM-LR rewards (`--reward_version v2 --reward_weights 0.3,0.1,0.5,0.1` for the normalized reward variant).

See the [WalkVLM-LR guide](../README.md) for setup, training commands, and offline checks, and [`../eval/README.md`](../eval/README.md) for ROUGE / Keyword Density evaluation.

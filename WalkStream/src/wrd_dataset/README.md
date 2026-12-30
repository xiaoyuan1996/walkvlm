# WRD 数据集

从仓库根目录执行下面的命令，下载 WRD 训练集和测试集：

```bash
(cd WalkStream/src/wrd_dataset && bash download_wrd.sh)
```

需要 `wget` 或 `curl` 及 `unzip`。脚本将 `WRD.zip` 和 `WRD_test.zip` 下载到本目录，使用 `unzip -o` 在本目录解压（会覆盖同名文件），成功后删除两个 zip 文件。脚本只处理下载和解压，不提取视频帧、不生成 OTP 特征，也不生成 GRPO 关键词。

## 完整 V4 关键词标注

[下载原始 JSON](./annotations/train_v4_with_keywords.json) · [下载保留修改时间的 tar.gz](./annotations/train_v4_with_keywords.tar.gz) · [SHA-256 校验清单](./annotations/SHA256SUMS)

原文件虽然以 `.json` 结尾，格式是 **JSON Lines**：每行一个样本，共 **97,894 条**。每行包含 `video`、`frame_path`、`reminder`、`reminder_type` 和非空 `keywords` 列表。团队确认关键词由 Qwen2.5-72B 生成；本次补发的是留存的原文件，没有按提醒文本重新生成。逐行核对 `WRD.zip` 中的 `train_v4.json`：97,894 条的上述四个原字段均一致；基础清单共有 97,898 个不同的 `frame_path`，另四条不在带标签文件中。请按 `frame_path` 匹配，不要按行号合并。

要保留原始修改时间，请使用 `.tar.gz`。Git 不记录普通文件的修改时间，单独下载 JSON 也不保证保留。以下命令从仓库根目录运行，在新建的临时目录中解压，不覆盖工作区文件（需要支持 PAX 纳秒时间的 `tar` 和文件系统）：

```bash
annotations=WalkStream/src/wrd_dataset/annotations
(cd "$annotations" && shasum -a 256 -c SHA256SUMS)
out=$(mktemp -d)
tar -xzf "$annotations/train_v4_with_keywords.tar.gz" -C "$out"
cmp "$annotations/train_v4_with_keywords.json" "$out/train_v4_with_keywords.json"
python3 -c 'import os, sys; print(os.stat(sys.argv[1]).st_mtime_ns)' "$out/train_v4_with_keywords.json"
```

最后一行应输出 `1761626969485645553`，即 **2025-10-28 04:49:29.485645553 UTC**。这是源文件的修改时间，不是 GitHub 发布日期或训练日期。

## 配套使用

只核验标注不需要视频、图片或 GPU。从仓库根目录运行：

```bash
python3 WalkVLM-LR/checks/check_keywords.py WalkStream/src/wrd_dataset/annotations/train_v4_with_keywords.json
```

训练时直接把带标签文件作为 `--dataset_path`，不需要合并基础清单。另行准备 WRD 对应帧，把 `--image_root` 指向能找到 `<frame_path>/8.jpg`（或 `.jpeg`、`.png`）的根目录。可复制的严格标注训练命令见[提醒生成说明](../reminder_generation/README.md)。[WAD 原始关键词标注](../../../wad_dataset/train_withkey.json) 是另一份训练文件，不属于 WRD。

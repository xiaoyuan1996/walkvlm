"""评测 EAD 危险等级分类器。

读取 train_EAD.py 保存的 checkpoint，在指定 split 的特征上评估：
  - 整体 accuracy
  - 每类 precision / recall / F1 / support
  - 混淆矩阵
  - TRF：C 类（触发信号）的 F1，对应论文的 Temporal Redundancy F1-Score

用法：
    python eval_EAD.py --checkpoint ead_model.pth \
        --data_dir /tmp/ead_features --split test \
        --annotations /tmp/data/WalkTriggerDataset-v1/human_annotated/annotations.jsonl

    # 不指定 --split 则评测 data_dir 下全部样本
    python eval_EAD.py --checkpoint ead_model.pth --data_dir /tmp/ead_features
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from EAD import VisionDangerClassification

LABEL_TO_ID = {"A": 0, "B": 1, "C": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}
LABELS = ["A", "B", "C"]


def parse_label(raw_label):
    """与 train_EAD.py 一致：取最后一个 token 作为 A/B/C。"""
    if raw_label is None:
        return None
    text = str(raw_label).strip().split()
    if not text:
        return None
    return LABEL_TO_ID.get(text[-1])


class FeatureDataset(Dataset):
    """从 *_features.json 读取特征，可按 sample_id 白名单过滤。"""

    def __init__(self, data_dir, allowed_sample_ids=None):
        self.data_dir = Path(data_dir).expanduser().resolve()
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        self.samples = []
        # sample_id 形如 "<source_id>_t000001000ms_C"，据此可在解析大文件前整目录跳过
        allowed_video_ids = None
        if allowed_sample_ids is not None:
            allowed_video_ids = {sid.split("_")[0] for sid in allowed_sample_ids}

        for json_file in sorted(self.data_dir.rglob("*_features.json")):
            video_id = json_file.parent.name
            if allowed_video_ids is not None and video_id not in allowed_video_ids:
                print(f"Skip {video_id}: 不属于所选 split", flush=True)
                continue
            with open(json_file, "r", encoding="utf-8") as f:
                frames_data = json.load(f)
            for frame_data in frames_data:
                visual_features = frame_data.get("visual_features")
                label_id = parse_label(frame_data.get("label"))
                if visual_features is None or label_id is None:
                    continue
                sample_id = frame_data.get("sample_id")
                if allowed_sample_ids is not None and sample_id not in allowed_sample_ids:
                    continue
                self.samples.append((visual_features, label_id, sample_id))

        if not self.samples:
            raise ValueError(f"No usable samples found under {self.data_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        visual_features, label_id, sample_id = self.samples[idx]
        return (
            torch.tensor(np.array(visual_features, dtype=np.float32), dtype=torch.float32),
            torch.tensor(label_id, dtype=torch.long),
            sample_id,
        )


def collate_fn(batch):
    """按 batch 内最长序列补零，序列长度不一时也能成批。"""
    features, labels, sample_ids = zip(*batch)
    seq_lengths = [f.size(0) for f in features]
    max_len = max(seq_lengths)
    hidden = features[0].size(1)

    padded = torch.zeros(len(features), max_len, hidden, dtype=torch.float32)
    for i, f in enumerate(features):
        padded[i, : f.size(0)] = f
    return padded, torch.stack(labels), list(sample_ids)


def load_allowed_sample_ids(annotations_path, split):
    """从 annotations.jsonl + split 名称取该 split 的 sample_id 集合。"""
    allowed = set()
    with open(annotations_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("split") == split:
                allowed.add(rec["sample_id"])
    return allowed


def compute_metrics(y_true, y_pred, num_classes=3):
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1

    per_class = {}
    for c in range(num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        support = confusion[c, :].sum()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[ID_TO_LABEL[c]] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support),
        }

    accuracy = float(np.trace(confusion)) / max(len(y_true), 1)
    macro_f1 = float(np.mean([m["f1"] for m in per_class.values()]))
    return accuracy, macro_f1, per_class, confusion


def run_evaluation(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    allowed = None
    if args.split:
        if not args.annotations:
            raise ValueError("--annotations is required when --split is set")
        allowed = load_allowed_sample_ids(args.annotations, args.split)
        print(f"Split '{args.split}': {len(allowed)} 个 sample_id", flush=True)

    dataset = FeatureDataset(args.data_dir, allowed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_fn)
    print(f"待评测样本 {len(dataset)} 条，device={device}", flush=True)

    # checkpoint 只含张量和基础类型，用 weights_only=True 避免反序列化任意对象
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}

    input_dim = checkpoint.get("config", {}).get("input_dim", args.input_dim) \
        if isinstance(checkpoint, dict) else args.input_dim
    model = VisionDangerClassification(input_dim=input_dim, num_classes=len(LABELS))
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    y_true, y_pred, records = [], [], []
    with torch.no_grad():
        for inputs, targets, sample_ids in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            y_true.extend(targets.numpy().tolist())
            y_pred.extend(preds.tolist())
            for sid, t, p in zip(sample_ids, targets.numpy().tolist(), preds.tolist()):
                records.append({
                    "sample_id": sid,
                    "true": ID_TO_LABEL[t],
                    "pred": ID_TO_LABEL[p],
                    "correct": bool(t == p),
                })

    accuracy, macro_f1, per_class, confusion = compute_metrics(y_true, y_pred)

    # TRF：把 C 视为触发信号，其余为非触发，算二分类 F1
    c_id = LABEL_TO_ID["C"]
    tp = int(sum(1 for t, p in zip(y_true, y_pred) if t == c_id and p == c_id))
    fp = int(sum(1 for t, p in zip(y_true, y_pred) if t != c_id and p == c_id))
    fn = int(sum(1 for t, p in zip(y_true, y_pred) if t == c_id and p != c_id))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    trf = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    summary = {
        "checkpoint": str(args.checkpoint),
        "data_dir": str(args.data_dir),
        "split": args.split,
        "num_samples": len(y_true),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "TRF": trf,
        "trigger_precision": precision,
        "trigger_recall": recall,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": confusion.tolist(),
        },
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n混淆矩阵（行=真值，列=预测）:")
    print("        " + "  ".join(f"{lb:>5}" for lb in LABELS))
    for i, lb in enumerate(LABELS):
        print(f"  {lb:>4}  " + "  ".join(f"{v:>5}" for v in confusion[i]))

    if args.output_file:
        out_path = Path(args.output_file).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({**summary, "results": records}, f, ensure_ascii=False, indent=2)
        print(f"\n逐样本结果已写入 {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the EAD danger-grade classifier.")
    parser.add_argument("--checkpoint", required=True, help="train_EAD.py 保存的 checkpoint 路径")
    parser.add_argument("--data_dir", required=True, help="含 '*_features.json' 的目录")
    parser.add_argument("--split", default=None, choices=("train", "validation", "test"),
                        help="只评测该 split；需同时提供 --annotations")
    parser.add_argument("--annotations", default=None,
                        help="human_annotated/annotations.jsonl，用于按 split 过滤")
    parser.add_argument("--output_file", default=None, help="可选：保存逐样本结果的 JSON 路径")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--input_dim", type=int, default=1536)
    parser.add_argument("--device", default=None, help="如 'cuda:0' 或 'cpu'")
    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())

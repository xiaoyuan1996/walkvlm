import os
import argparse
from pathlib import Path
import torch
import json
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.preprocessing import LabelEncoder
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from tqdm import tqdm
from EAD import VisionDangerClassification

class VideoDataset(Dataset):
    def __init__(self, data_dir, allowed_sample_ids=None):
        self.data_dir = data_dir
        self.video_folders = self._get_video_folders(data_dir)
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(["A", "B", "C"])  
        self.allowed_sample_ids = allowed_sample_ids
        self.visual_features = []
        self.labels = []
        self._load_data()

    def _get_video_folders(self, data_dir):
        video_folders = []
        for root, dirs, files in os.walk(data_dir):
            for dir_name in dirs:
                video_folders.append(os.path.join(root, dir_name))
        print(f"Found {len(video_folders)} video folders.") 
        return video_folders

    def _load_data(self):
        # sample_id 形如 "<source_id>_t000001000ms_C"，据此可在解析大文件前整目录跳过
        allowed_video_ids = None
        if self.allowed_sample_ids is not None:
            allowed_video_ids = {sid.split("_")[0] for sid in self.allowed_sample_ids}

        for video_folder in self.video_folders:
            video_id = os.path.basename(video_folder)
            if allowed_video_ids is not None and video_id not in allowed_video_ids:
                print(f"Skip {video_folder}: 不属于所选 split")
                continue

            print(f"Processing video folder: {video_folder}")  

            json_file_path = os.path.join(video_folder, f"{os.path.basename(video_folder)}_features.json")
            if not os.path.exists(json_file_path):
                print(f"Warning: JSON file not found for {video_folder}. Skipping.")
                continue

            with open(json_file_path, 'r') as f:
                frames_data = json.load(f)
            
            print(f"Processing {len(frames_data)} frames in {json_file_path}.") 

            for frame_data in frames_data:
                if self.allowed_sample_ids is not None:
                    sample_id = frame_data.get("sample_id")
                    if sample_id not in self.allowed_sample_ids:
                        continue

                visual_features = np.array(frame_data['visual_features'], dtype=np.float32)

                label = frame_data['label'].split()[1] 
                
                try:
                    label = self.label_encoder.transform([label])[0]
                except ValueError:
                    print(f"Unknown label found: {label}. Skipping this entry.")
                    continue  
                
                self.visual_features.append(torch.tensor(visual_features, dtype=torch.float32))
                self.labels.append(torch.tensor(label, dtype=torch.long))

    def __len__(self):
        return len(self.visual_features)

    def __getitem__(self, idx):
        return self.visual_features[idx], self.labels[idx]

class MLPModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, output_dim=3):
        super(MLPModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

class VisualDangerClassificationHead(nn.Module):
    def __init__(self, input_dim=1536, num_classes=3, dropout_rate=0.5):
        super(VisualDangerClassificationHead, self).__init__()
        
        self.pooling = nn.AdaptiveAvgPool1d(1) 
        
        self.fc1 = nn.Linear(input_dim, 1024)   
        self.fc2 = nn.Linear(1024, 512)         
        self.fc21 = nn.Linear(512, 512)
        self.fc22 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, num_classes)  
        
        self.dropout = nn.Dropout(dropout_rate) 

    def forward(self, x):
        x = x.transpose(1, 2)  
        x = self.pooling(x)    
        x = x.squeeze(-1)       
        x = torch.relu(self.fc1(x))   
        x = self.dropout(x)           
        x = torch.relu(self.fc2(x))   
        x = torch.relu(self.fc21(x))   
        x = torch.relu(self.fc22(x))   
        x = self.fc3(x)               
        
        return x  
    

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        inputs = F.softmax(inputs, dim=1)
        
        targets = F.one_hot(targets, num_classes=inputs.size(1)).float()
        
        p_t = (inputs * targets).sum(dim=1)
        loss = -self.alpha * (1 - p_t) ** self.gamma * torch.log(p_t + 1e-8)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class LabelSmoothingLoss(nn.Module):
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.smoothing = smoothing
    
    def forward(self, outputs, targets):
        n_class = outputs.size(1)
        one_hot = torch.zeros_like(outputs).scatter(1, targets.unsqueeze(1), 1)
        one_hot = one_hot * (1 - self.smoothing) + self.smoothing / n_class
        loss = -(one_hot * F.log_softmax(outputs, dim=1)).sum(dim=1)
        return loss.mean()

def total_loss(logits, labels, focal_loss_fn=None, label_smoothing_fn=None):
    cross_entropy_loss = F.cross_entropy(logits, labels)  
    
    focal_loss = focal_loss_fn(logits, labels) if focal_loss_fn else 0
    label_smoothing_loss = label_smoothing_fn(logits, labels) if label_smoothing_fn else 0
    
    return cross_entropy_loss + focal_loss + label_smoothing_loss  


def init_distributed_training(backend='nccl'):
    dist.init_process_group(backend)
    torch.cuda.set_device(dist.get_rank())

def load_allowed_sample_ids(annotations_path, split):
    """从 annotations.jsonl 取指定 split 的 sample_id 集合。"""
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


def pad_collate(batch):
    """按 batch 内最长序列补零，序列长度不一时也能成批。"""
    features, labels = zip(*batch)
    max_len = max(f.size(0) for f in features)
    hidden = features[0].size(1)

    padded = torch.zeros(len(features), max_len, hidden, dtype=torch.float32)
    for i, f in enumerate(features):
        padded[i, : f.size(0)] = f
    return padded, torch.stack(labels)


class CachedDataset(Dataset):
    """直接复用 torch.save 出来的 (features, labels)，避免多卡时每个 rank 重复解析 JSON。"""

    def __init__(self, visual_features, labels):
        self.visual_features = visual_features
        self.labels = labels

    def __len__(self):
        return len(self.visual_features)

    def __getitem__(self, idx):
        return self.visual_features[idx], self.labels[idx]


def build_dataset(args, allowed_sample_ids):
    """构造训练集；给了 --cache_path 时优先读缓存，rank 0 负责首次生成。"""
    cache_path = args.cache_path
    if cache_path and os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        if blob.get("split") == args.split and blob.get("num_samples") == len(blob["labels"]):
            print(f"Loaded feature cache {cache_path} ({len(blob['labels'])} samples)")
            return CachedDataset(blob["features"], blob["labels"])
        print(f"Cache {cache_path} 与当前 split 不匹配，重新生成")

    dataset = VideoDataset(args.data_dir, allowed_sample_ids=allowed_sample_ids)
    print(f"Loaded {len(dataset)} training samples.")

    if cache_path:
        cache_file = Path(cache_path).expanduser().resolve()
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_file.with_suffix(cache_file.suffix + ".tmp")
        torch.save(
            {
                "features": dataset.visual_features,
                "labels": dataset.labels,
                "split": args.split,
                "num_samples": len(dataset),
            },
            tmp_file,
        )
        os.replace(tmp_file, cache_file)
        print(f"Saved feature cache to {cache_file}")

    return dataset


def get_data_loader(dataset, batch_size=32, num_workers=8):
    """DDP 下必须用 DistributedSampler 分片，否则每张卡都会跑全量数据、没有任何加速。"""
    sampler = None
    if dist.is_available() and dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=True, drop_last=False)
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                            num_workers=num_workers, collate_fn=pad_collate)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, collate_fn=pad_collate)
    return loader, sampler

def train_model(model, train_loader, epochs=60, batch_size=32, lr=1e-4, label_smoothing=0.1,
                sampler=None):
    model.train()
    focal_loss_fn = FocalLoss()
    label_smoothing_fn = LabelSmoothingLoss(smoothing=label_smoothing)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    is_ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_ddp else 0

    for epoch in range(epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        running_loss = 0.0
        correct_preds = 0
        total_preds = 0

        for inputs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}",
                                   dynamic_ncols=True, disable=(rank != 0)):
            inputs, targets = inputs.cuda(), targets.cuda()

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = total_loss(outputs, targets, focal_loss_fn=focal_loss_fn, label_smoothing_fn=label_smoothing_fn)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            correct_preds += (predicted == targets).sum().item()
            total_preds += targets.size(0)

        epoch_loss = running_loss / len(train_loader)
        accuracy = (correct_preds / total_preds) * 100

        if is_ddp:
            # 多卡时把各 rank 的统计量汇总，报的是全局准确率
            stats = torch.tensor([running_loss, correct_preds, total_preds], dtype=torch.float64, device="cuda")
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            global_loss, global_correct, global_total = stats.tolist()
            epoch_loss = global_loss / (len(train_loader) * dist.get_world_size())
            accuracy = (global_correct / global_total) * 100

        if rank == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}, Accuracy: {accuracy:.2f}%", flush=True)

def main():
    parser = argparse.ArgumentParser(description="Train the EAD environment awareness discriminator.")
    parser.add_argument("--data_dir", default="", help="Directory containing '*_features.json' files.")
    parser.add_argument("--output_path", default="ead_model.pth", help="Path to save the trained checkpoint.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--input_dim", type=int, default=1536)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--annotations", default=None,
                        help="annotations.jsonl，用于按 split 过滤训练样本")
    parser.add_argument("--split", default=None, choices=("train", "validation", "test"),
                        help="只用该 split 训练；不给则使用 data_dir 下全部样本")
    parser.add_argument("--cache_path", default=None,
                        help="可选：把解析好的特征缓存成 .pt，多卡/多次训练时避免重复解析 JSON")
    args = parser.parse_args()

    if not args.data_dir:
        parser.error("--data_dir is required")
    if args.split and not args.annotations:
        parser.error("--annotations is required when --split is set")

    allowed_sample_ids = None
    if args.split:
        allowed_sample_ids = load_allowed_sample_ids(args.annotations, args.split)
        print(f"Split '{args.split}': {len(allowed_sample_ids)} 个 sample_id")

    init_distributed_training()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    print(f"world_size={world_size}, rank={rank}", flush=True)

    if args.cache_path:
        # rank 0 解析 JSON 并写缓存，其余 rank 等它写完再读，避免 8 份重复解析
        if rank == 0:
            dataset = build_dataset(args, allowed_sample_ids)
        dist.barrier()
        if rank != 0:
            dataset = build_dataset(args, allowed_sample_ids)
    else:
        dataset = build_dataset(args, allowed_sample_ids)

    train_loader, sampler = get_data_loader(dataset, args.batch_size, args.num_workers)

    # 初始化模型
    model = VisionDangerClassification(input_dim=args.input_dim, num_classes=3)
    model = model.cuda()

    model = DDP(model, device_ids=[torch.cuda.current_device()])

    train_model(model, train_loader, epochs=args.epochs, lr=args.lr,
                label_smoothing=args.label_smoothing, sampler=sampler)

    # 仅在 rank 0 保存，避免多进程写同一个文件
    if rank == 0:
        output_path = Path(args.output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.module.state_dict(),
                "label_to_id": {"A": 0, "B": 1, "C": 2},
                "config": {
                    "input_dim": args.input_dim,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "label_smoothing": args.label_smoothing,
                    "train_split": args.split,
                    "num_train_samples": len(train_loader.dataset),
                    "world_size": world_size,
                },
            },
            output_path,
        )
        print(f"Saved EAD checkpoint to {output_path}")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()

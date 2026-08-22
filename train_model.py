"""
AI-Based Skin Disease Detection - Model Training Pipeline
Classes: NORMAL_SKIN (0) vs PSORIASIS (1)
Architecture: EfficientNet-B0 (Transfer Learning with ImageNet weights, fallback to ResNet50)
Split: 80% Train / 10% Validation / 10% Test (Stratified, Seed=42, Deduplicated)
"""

import os
import sys
import json
import time
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np

# Ensure custom local library path is accessible if present
LOCAL_LIBS = r"C:\pylibs"
if os.path.exists(LOCAL_LIBS) and LOCAL_LIBS not in sys.path:
    sys.path.insert(0, LOCAL_LIBS)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

torch.set_num_threads(max(4, os.cpu_count() or 4))

RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

DEFAULT_DATASET_PATHS = [
    r"c:\Users\thima\Downloads\phsoriasis image collection",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset"),
    os.path.dirname(os.path.abspath(__file__)),
    os.path.join(os.path.expanduser("~"), "Downloads", "phsoriasis image collection")
]

CLASS_NAMES = ["NORMAL_SKIN", "PSORIASIS"]
CLASS_DISPLAY_NAMES = {
    "NORMAL_SKIN": "Normal Skin",
    "PSORIASIS": "Psoriasis"
}
CLASS_TO_IDX = {"NORMAL_SKIN": 0, "PSORIASIS": 1}
IDX_TO_CLASS = {0: "NORMAL_SKIN", 1: "PSORIASIS"}

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def find_dataset_directory(custom_path=None):
    candidate_paths = []
    if custom_path:
        candidate_paths.append(custom_path)
    candidate_paths.extend(DEFAULT_DATASET_PATHS)

    for path in candidate_paths:
        if not path or not os.path.exists(path):
            continue
        normal_dir = os.path.join(path, "NORMAL_SKIN")
        psoriasis_dir = os.path.join(path, "PSORIASIS")
        if os.path.isdir(normal_dir) and os.path.isdir(psoriasis_dir):
            return os.path.abspath(path)

    return None


def verify_and_preload_image(args):
    """Parallel worker: verifies image, calculates hash, and pre-resizes to 224x224 RGB uint8."""
    fpath, fname, cls, label = args
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ext = os.path.splitext(fname)[1].lower()

    if ext not in supported_exts:
        return {"status": "unsupported", "class": cls, "file": fname}

    try:
        with Image.open(fpath) as img:
            img.verify()
        with Image.open(fpath) as img:
            rgb_img = img.convert('RGB')
            # 224x224 resize
            resized = rgb_img.resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.array(resized, dtype=np.uint8)
            img_hash = hashlib.md5(rgb_img.tobytes()).hexdigest()

        return {
            "status": "valid",
            "class": cls,
            "file": fname,
            "label": label,
            "path": fpath,
            "hash": img_hash,
            "data": arr
        }
    except Exception as e:
        return {"status": "corrupted", "class": cls, "file": fname, "error": str(e)}


def inspect_and_load_dataset(data_dir):
    print("=" * 70)
    print("STEP 1: DATASET VERIFICATION & PRE-TRAINING INTEGRITY CHECK")
    print(f"Root Directory: {data_dir}")
    print("=" * 70)

    all_tasks = []
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(data_dir, cls)
        label = CLASS_TO_IDX[cls]
        for fname in os.listdir(cls_dir):
            fpath = os.path.join(cls_dir, fname)
            if os.path.isfile(fpath):
                all_tasks.append((fpath, fname, cls, label))

    print(f"Total raw files queued across classes: {len(all_tasks)}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as executor:
        results = list(executor.map(verify_and_preload_image, all_tasks))
    print(f"Dataset integrity scan and pre-processing completed in {time.time() - t0:.2f}s")

    usable_arrays = []
    usable_labels = []
    usable_paths = []
    stats = {
        "NORMAL_SKIN": {"total": 0, "valid": 0, "corrupted": 0, "unsupported": 0, "duplicates": 0, "hashes": {}, "count": 0},
        "PSORIASIS": {"total": 0, "valid": 0, "corrupted": 0, "unsupported": 0, "duplicates": 0, "hashes": {}, "count": 0}
    }

    for r in results:
        cls = r["class"]
        st = r["status"]
        stats[cls]["total"] += 1

        if st == "valid":
            stats[cls]["valid"] += 1
            h = r["hash"]
            if h in stats[cls]["hashes"]:
                stats[cls]["duplicates"] += 1
            else:
                stats[cls]["hashes"][h] = r["path"]
                stats[cls]["count"] += 1
                usable_arrays.append(r["data"])
                usable_labels.append(r["label"])
                usable_paths.append(r["path"])
        elif st == "corrupted":
            stats[cls]["corrupted"] += 1
        elif st == "unsupported":
            stats[cls]["unsupported"] += 1

    for cls in CLASS_NAMES:
        s = stats[cls]
        cls_dir = os.path.join(data_dir, cls)
        print(f"\nClass [{cls}] ({CLASS_DISPLAY_NAMES[cls]}):")
        print(f"  - Folder path:               {cls_dir}")
        print(f"  - Total files in directory:  {s['total']}")
        print(f"  - Valid readable images:     {s['valid']}")
        print(f"  - Exact duplicates detected: {s['duplicates']}")
        print(f"  - Corrupted / unreadable:    {s['corrupted']}")
        print(f"  - Unsupported extensions:    {s['unsupported']}")
        print(f"  - Unique usable images:      {s['count']}")

    print("\n" + "-" * 70)
    total_unique = len(usable_labels)
    print(f"Total Unique Usable Dataset: {total_unique} images across 2 classes")
    print(f"Class Imbalance Ratio (PSORIASIS / NORMAL_SKIN): {stats['PSORIASIS']['count'] / max(1, stats['NORMAL_SKIN']['count']):.2f}")
    print("=" * 70)

    X_all = np.stack(usable_arrays, axis=0) # Shape: (N, 224, 224, 3) uint8
    y_all = np.array(usable_labels, dtype=np.int64)

    return X_all, y_all, usable_paths, stats


def create_splits(X_all, y_all):
    indices = np.arange(len(y_all))

    train_idx, temp_idx, y_train, y_temp = train_test_split(
        indices,
        y_all,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y_all
    )

    val_idx, test_idx, y_val, y_test = train_test_split(
        temp_idx,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=y_temp
    )

    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    X_test, y_test = X_all[test_idx], y_all[test_idx]

    print("\n" + "=" * 70)
    print("STEP 2: STRATIFIED REPRODUCIBLE DATASET SPLIT (Seed = 42)")
    print("=" * 70)
    print(f"Total Unique Images:  {len(y_all)}")
    print(f"  - Train Set (80%):  {len(y_train)} images "
          f"[NORMAL_SKIN: {int(np.sum(y_train == 0))}, PSORIASIS: {int(np.sum(y_train == 1))}]")
    print(f"  - Val Set   (10%):  {len(y_val)} images "
          f"[NORMAL_SKIN: {int(np.sum(y_val == 0))}, PSORIASIS: {int(np.sum(y_val == 1))}]")
    print(f"  - Test Set  (10%):  {len(y_test)} images "
          f"[NORMAL_SKIN: {int(np.sum(y_test == 0))}, PSORIASIS: {int(np.sum(y_test == 1))}]")
    print("=" * 70)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def numpy_to_normalized_tensor(X_arr):
    """Convert uint8 (N, 224, 224, 3) to normalized float32 tensor (N, 3, 224, 224)."""
    tensor = torch.from_numpy(X_arr).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(NORM_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(NORM_STD).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor


def train_model(args):
    data_dir = find_dataset_directory(args.data_dir)
    if not data_dir:
        print("[-] ERROR: Could not locate NORMAL_SKIN and PSORIASIS dataset directories.")
        sys.exit(1)

    X_all, y_all, usable_paths, stats = inspect_and_load_dataset(data_dir)
    if len(y_all) < 10:
        print("[-] ERROR: Insufficient usable images found for training.")
        sys.exit(1)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = create_splits(X_all, y_all)

    if args.dry_run or args.inspect_only:
        print("\n[OK] Verification completed successfully.")
        print("[OK] All dataset paths, image counts, deduplication, and splits are verified.")
        print(f"[OK] Detected dataset root: {data_dir}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[+] Execution Compute Device: {device}")
    if torch.cuda.is_available():
        print(f"    GPU: {torch.cuda.get_device_name(0)}")

    # 1. Compute class weights for loss function
    count_normal = int(np.sum(y_train == 0))
    count_psoriasis = int(np.sum(y_train == 1))
    total_train = len(y_train)

    weight_0 = total_train / (2.0 * max(1, count_normal))
    weight_1 = total_train / (2.0 * max(1, count_psoriasis))
    class_weights = torch.tensor([weight_0, weight_1], dtype=torch.float).to(device)

    print(f"\n[+] Class Weights Applied to Loss Function:")
    print(f"    NORMAL_SKIN (0): {weight_0:.4f} (count: {count_normal})")
    print(f"    PSORIASIS   (1): {weight_1:.4f} (count: {count_psoriasis})")

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 2. Convert to normalized tensors
    print("\n[+] Normalizing dataset tensors with ImageNet mean & standard deviation...")
    t_X_train = numpy_to_normalized_tensor(X_train)
    t_y_train = torch.from_numpy(y_train)

    t_X_val = numpy_to_normalized_tensor(X_val)
    t_y_val = torch.from_numpy(y_val)

    t_X_test = numpy_to_normalized_tensor(X_test)
    t_y_test = torch.from_numpy(y_test)

    # 3. Load pretrained EfficientNet-B0 backbone
    print("\n" + "=" * 70)
    print("STEP 3: INITIALIZING PRETRAINED EFFICIENTNET-B0 TRANSFER LEARNING BACKBONE")
    print("=" * 70)

    weights = models.EfficientNet_B0_Weights.DEFAULT
    full_model = models.efficientnet_b0(weights=weights)
    in_features = full_model.classifier[1].in_features

    # Feature extractor (features + avgpool)
    class BackboneExtractor(nn.Module):
        def __init__(self, effnet):
            super().__init__()
            self.features = effnet.features
            self.avgpool = effnet.avgpool
        def forward(self, x):
            x = self.features(x)
            x = self.avgpool(x)
            return torch.flatten(x, 1)

    backbone = BackboneExtractor(full_model).to(device)
    backbone.eval()

    def batch_extract(X_tensor, batch_size=128):
        feats_list = []
        n = X_tensor.size(0)
        with torch.no_grad():
            for i in range(0, n, batch_size):
                batch = X_tensor[i:i+batch_size].to(device)
                f = backbone(batch)
                feats_list.append(f.cpu())
        return torch.cat(feats_list, dim=0)

    print("[+] Extracting dense feature embeddings in fast batches...")
    t0 = time.time()
    train_feats = batch_extract(t_X_train, batch_size=128)
    val_feats = batch_extract(t_X_val, batch_size=128)
    test_feats = batch_extract(t_X_test, batch_size=128)
    print(f"[+] All embeddings extracted in {time.time() - t0:.2f}s (Embedding dim: {train_feats.size(1)})")

    # 4. Classifier Head Architecture with Dropout
    classifier_head = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 2)
    ).to(device)

    feat_train_dataset = TensorDataset(train_feats, t_y_train)
    feat_val_dataset = TensorDataset(val_feats, t_y_val)
    feat_test_dataset = TensorDataset(test_feats, t_y_test)

    feat_train_loader = DataLoader(feat_train_dataset, batch_size=args.batch_size, shuffle=True)
    feat_val_loader = DataLoader(feat_val_dataset, batch_size=args.batch_size, shuffle=False)
    feat_test_loader = DataLoader(feat_test_dataset, batch_size=args.batch_size, shuffle=False)

    optimizer = optim.AdamW(classifier_head.parameters(), lr=args.lr_head, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    # -------------------------------------------------------------
    # STAGE 1 & 2: Training & Validation Monitoring with Early Stopping
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STAGE 1 & 2: CLASSIFIER HEAD OPTIMIZATION & VALIDATION MONITORING")
    print("=" * 70)

    best_val_loss = float('inf')
    best_val_f1 = 0.0
    best_head_state = None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        classifier_head.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for feats, labels in feat_train_loader:
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = classifier_head(feats)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * feats.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        tr_loss = running_loss / max(1, total)
        tr_acc = correct / max(1, total)

        # Validation
        classifier_head.eval()
        val_running_loss = 0.0
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for feats, labels in feat_val_loader:
                feats, labels = feats.to(device), labels.to(device)
                outputs = classifier_head(feats)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * feats.size(0)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(labels.cpu().numpy())

        val_loss = val_running_loss / max(1, len(val_targets))
        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average='macro', zero_division=0)
        elapsed = time.time() - t0

        scheduler.step(val_loss)

        improved = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_f1 = val_f1
            best_head_state = {k: v.cpu().clone() for k, v in classifier_head.state_dict().items()}
            patience_counter = 0
            improved = True
        else:
            patience_counter += 1

        status_marker = "[SAVED BEST]" if improved else f"(Patience {patience_counter}/{args.patience})"
        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:.2f}s) | "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}% F1: {val_f1:.4f} | {status_marker}")

        if patience_counter >= args.patience:
            print(f"\n[!] Early stopping triggered at epoch {epoch}.")
            break

    if best_head_state:
        classifier_head.load_state_dict({k: v.to(device) for k, v in best_head_state.items()})

    # Assemble full end-to-end model for inference
    full_model.classifier = classifier_head.cpu()

    # -------------------------------------------------------------
    # STEP 8: EVALUATION ON UNTOUCHED TEST SET
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 8: FINAL EVALUATION ON UNTOUCHED TEST SPLIT (10%)")
    print("=" * 70)

    classifier_head.eval()
    test_running_loss = 0.0
    y_pred = []
    y_true = []
    y_probs = []

    with torch.no_grad():
        for feats, labels in feat_test_loader:
            feats, labels = feats.to(device), labels.to(device)
            outputs = classifier_head(feats)
            loss = criterion(outputs, labels)
            test_running_loss += loss.item() * feats.size(0)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            y_pred.extend(preds.cpu().numpy())
            y_true.extend(labels.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    test_loss = test_running_loss / max(1, len(y_true))
    test_acc = accuracy_score(y_true, y_pred)
    test_macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    precision_w = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_w = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_w = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)

    print(f"\n>>> OVERALL TEST PERFORMANCE RESULTS <<<")
    print(f"  - Test Loss:              {test_loss:.4f}")
    print(f"  - Test Accuracy:          {test_acc * 100:.2f}%")
    print(f"  - Test Precision (Wtd):   {precision_w * 100:.2f}%")
    print(f"  - Test Recall (Wtd):      {recall_w * 100:.2f}%")
    print(f"  - Test F1-Score (Wtd):    {f1_w * 100:.2f}%")
    print(f"  - Test Macro F1-Score:    {test_macro_f1 * 100:.2f}%")

    print("\n>>> CONFUSION MATRIX <<<")
    print(f"                    Predicted: NORMAL_SKIN    Predicted: PSORIASIS")
    print(f"Actual: NORMAL_SKIN        {cm[0][0]:<15d}           {cm[0][1]:<15d}")
    print(f"Actual: PSORIASIS          {cm[1][0]:<15d}           {cm[1][1]:<15d}")

    print("\n>>> PER-CLASS DETAILED BREAKDOWN <<<")
    for i, cname in enumerate(CLASS_NAMES):
        support_cnt = int(np.sum(y_true == i))
        print(f"  [{cname}] ({CLASS_DISPLAY_NAMES[cname]}):")
        print(f"     - Precision: {precision_per_class[i] * 100:.2f}%")
        print(f"     - Recall:    {recall_per_class[i] * 100:.2f}%")
        print(f"     - F1-Score:  {f1_per_class[i] * 100:.2f}%")
        print(f"     - Support:   {support_cnt} images")

    print("\n" + classification_report(y_true, y_pred, target_names=[CLASS_DISPLAY_NAMES[c] for c in CLASS_NAMES], zero_division=0))

    # -------------------------------------------------------------
    # STEP 9 & 10: SAVE MODEL AND CLASS-NAME MAPPING
    # -------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    model_save_path = os.path.join(args.output_dir, "skin_classifier.pth")
    mapping_save_path = os.path.join(args.output_dir, "class_mapping.json")

    mapping_data = {
        "class_names": CLASS_NAMES,
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": {str(k): v for k, v in IDX_TO_CLASS.items()},
        "display_names": CLASS_DISPLAY_NAMES,
        "model_architecture": "efficientnet_b0",
        "input_size": [224, 224],
        "normalization": {
            "mean": NORM_MEAN,
            "std": NORM_STD
        },
        "test_metrics": {
            "accuracy": float(test_acc),
            "weighted_f1": float(f1_w),
            "macro_f1": float(test_macro_f1),
            "confusion_matrix": cm.tolist()
        }
    }

    with open(mapping_save_path, "w") as f:
        json.dump(mapping_data, f, indent=4)

    checkpoint = {
        "model_state_dict": full_model.state_dict(),
        "model_architecture": "efficientnet_b0",
        "num_classes": 2,
        "class_names": CLASS_NAMES,
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": IDX_TO_CLASS,
        "display_names": CLASS_DISPLAY_NAMES,
        "norm_mean": NORM_MEAN,
        "norm_std": NORM_STD,
        "input_size": 224,
        "test_accuracy": float(test_acc),
        "test_f1_weighted": float(f1_w)
    }

    torch.save(checkpoint, model_save_path)

    print("=" * 70)
    print(f"[OK] Model weights successfully saved to: {os.path.abspath(model_save_path)}")
    print(f"[OK] Class mapping metadata saved to:    {os.path.abspath(mapping_save_path)}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Skin Disease AI Classifier (EfficientNet-B0)")
    parser.add_argument("--data-dir", type=str, default=None, help="Root path containing NORMAL_SKIN and PSORIASIS")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for classifier training")
    parser.add_argument("--lr-head", type=float, default=1e-3, help="Learning rate for classification head")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--output-dir", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    parser.add_argument("--dry-run", action="store_true", help="Inspect and verify dataset without training")
    parser.add_argument("--inspect-only", action="store_true", help="Inspect and print image counts only")

    args = parser.parse_args()
    train_model(args)

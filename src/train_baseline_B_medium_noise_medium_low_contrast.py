import os
import json
import time
import copy
import random
import argparse
import shutil
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageFile, ImageEnhance

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from torchvision.transforms import functional as TF

from sklearn.metrics import accuracy_score, recall_score, f1_score, classification_report, confusion_matrix

ImageFile.LOAD_TRUNCATED_IMAGES = True


# =========================
# Utilities
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_txt(lines, path):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(str(line) + "\n")


def remove_dir_if_exists(path):
    path = Path(path)
    if path.exists() and path.is_dir():
        shutil.rmtree(path)
        print(f"[Deleted] {path}")


# =========================
# Dataset
# =========================
class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
        return image, label, path


class RawImageFolderWithPaths(datasets.ImageFolder):
    """
    返回原始 PIL image, label, path
    """
    def __getitem__(self, index):
        path, label = self.samples[index]
        img = self.loader(path)
        return img, label, path


def pil_add_gaussian_noise(img: Image.Image, std: float) -> Image.Image:
    """
    在 [0,1] 空间加高斯噪声，再转回 PIL
    """
    arr = np.asarray(img).astype(np.float32) / 255.0
    noise = np.random.normal(0.0, std, size=arr.shape)
    arr = np.clip(arr + noise, 0.0, 1.0)
    arr = (arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def pil_adjust_contrast(img: Image.Image, contrast_factor: float) -> Image.Image:
    """
    使用 PIL 调整对比度
    contrast_factor = 1.0 表示不变
    contrast_factor < 1.0 表示降低对比度
    contrast_factor > 1.0 表示增强对比度
    """
    enhancer = ImageEnhance.Contrast(img)
    return enhancer.enhance(contrast_factor)


def build_eval_transform(image_size=96, pretrained=False):
    """
    val / test 与 A 保持一致
    """
    if pretrained:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]

    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    return eval_tf


class TrainingSetBMediumNoiseMediumLowContrast(Dataset):
    """
    Train Set B:
    - 每张 clean 原图保留
    - 每张图额外补充一个 中等噪音 + 中度低对比度 版本
    总长度 = 原始训练集长度 * 2

    训练增强顺序尽量对齐 A:
    Resize -> RandomCrop(+padding) -> (optional HFlip) -> [加中等噪音 + 调整中度低对比度(仅增强版本)] -> ToTensor -> Normalize
    """
    def __init__(self, root, image_size=96, allow_hflip=False, pretrained=False,
                 noise_level=0.02, contrast_factor=0.4):
        self.base_dataset = RawImageFolderWithPaths(root)
        self.classes = self.base_dataset.classes
        self.class_to_idx = self.base_dataset.class_to_idx
        self.samples = self.base_dataset.samples

        self.image_size = image_size
        self.allow_hflip = allow_hflip
        self.noise_level = noise_level
        self.contrast_factor = contrast_factor

        if pretrained:
            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]
        else:
            mean = [0.5, 0.5, 0.5]
            std = [0.5, 0.5, 0.5]

        self.mean = mean
        self.std = std

        self.base_len = len(self.base_dataset)
        self.num_versions = 2   # clean + medium-noise-and-medium-low-contrast

    def __len__(self):
        return self.base_len * self.num_versions

    def apply_setA_style_geom_aug(self, img):
        """
        和 A 尽量保持一致:
        Resize -> RandomCrop(padding=...)
        """
        img = TF.resize(img, [self.image_size, self.image_size])

        padding = max(4, self.image_size // 12)
        img = TF.pad(img, padding=padding)

        i, j, h, w = transforms.RandomCrop.get_params(
            img, output_size=(self.image_size, self.image_size)
        )
        img = TF.crop(img, i, j, h, w)

        if self.allow_hflip and random.random() < 0.5:
            img = TF.hflip(img)

        return img

    def __getitem__(self, index):
        base_index = index % self.base_len
        version_id = index // self.base_len

        img, label, path = self.base_dataset[base_index]

        # 先做和 Set A 一样的基础几何增强
        img = self.apply_setA_style_geom_aug(img)

        # version_id == 0 : clean
        # version_id == 1 : medium-noise + medium-low-contrast
        if version_id == 1:
            img = pil_add_gaussian_noise(img, self.noise_level)
            img = pil_adjust_contrast(img, self.contrast_factor)

        img = TF.to_tensor(img)
        img = TF.normalize(img, mean=self.mean, std=self.std)

        return img, label, path


def make_dataloaders(data_root, image_size=96, batch_size=32, num_workers=4,
                     allow_hflip=False, pretrained=False, noise_level=0.02, contrast_factor=0.4):
    eval_tf = build_eval_transform(
        image_size=image_size,
        pretrained=pretrained
    )

    train_dir = Path(data_root) / "train"
    val_dir = Path(data_root) / "val"
    test_dir = Path(data_root) / "test"

    if not train_dir.exists():
        raise FileNotFoundError(f"train folder not found: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"val folder not found: {val_dir}")
    if not test_dir.exists():
        raise FileNotFoundError(f"test folder not found: {test_dir}")

    # 训练集：clean + 一个中等噪音&中度低对比度版本
    train_dataset = TrainingSetBMediumNoiseMediumLowContrast(
        train_dir,
        image_size=image_size,
        allow_hflip=allow_hflip,
        pretrained=pretrained,
        noise_level=noise_level,
        contrast_factor=contrast_factor
    )

    # val / test 与 A 保持一致
    val_dataset = ImageFolderWithPaths(val_dir, transform=eval_tf)
    test_dataset = ImageFolderWithPaths(test_dir, transform=eval_tf)

    class_names = train_dataset.classes
    num_classes = len(class_names)

    pin_memory_flag = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory_flag
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory_flag
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory_flag
    )

    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader, class_names, num_classes


# =========================
# Model
# =========================
def build_model(model_name: str, num_classes: int, pretrained: bool = False):
    model_name = model_name.lower()

    if model_name == "resnet18":
        if pretrained:
            try:
                weights = models.ResNet18_Weights.DEFAULT
                model = models.resnet18(weights=weights)
            except Exception:
                model = models.resnet18(pretrained=True)
        else:
            try:
                model = models.resnet18(weights=None)
            except Exception:
                model = models.resnet18(pretrained=False)

        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif model_name == "alexnet":
        if pretrained:
            try:
                weights = models.AlexNet_Weights.DEFAULT
                model = models.alexnet(weights=weights)
            except Exception:
                model = models.alexnet(pretrained=True)
        else:
            try:
                model = models.alexnet(weights=None)
            except Exception:
                model = models.alexnet(pretrained=False)

        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)

    elif model_name == "vgg16":
        if pretrained:
            try:
                weights = models.VGG16_Weights.DEFAULT
                model = models.vgg16(weights=weights)
            except Exception:
                model = models.vgg16(pretrained=True)
        else:
            try:
                model = models.vgg16(weights=None)
            except Exception:
                model = models.vgg16(pretrained=False)

        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError("model_name must be one of: resnet18, alexnet, vgg16")

    return model


def compute_class_weights(train_dataset, num_classes):
    """
    按 clean base train samples 统计类别权重即可。
    因为 B 只是把每个类别整体等比例扩成 2 倍，类别比例不变。
    """
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, label in train_dataset.samples:
        counts[label] += 1

    counts = np.maximum(counts, 1)
    weights = counts.sum() / (num_classes * counts)
    weights = torch.tensor(weights, dtype=torch.float32)
    return weights, counts


# =========================
# Training / Evaluation
# =========================
def run_one_epoch(model, loader, criterion, optimizer, device, scaler=None, train=True):
    if train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    all_targets = []
    all_preds = []
    all_paths = []

    for images, targets, paths in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            if scaler is not None and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, targets)
            else:
                outputs = model(images)
                loss = criterion(outputs, targets)

            if train:
                if scaler is not None and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        preds = torch.argmax(outputs, dim=1)

        running_loss += loss.item() * images.size(0)
        all_targets.extend(targets.detach().cpu().numpy().tolist())
        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_paths.extend(paths)

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_targets, all_preds)
    epoch_recall_macro = recall_score(all_targets, all_preds, average="macro", zero_division=0)
    epoch_f1_macro = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    return {
        "loss": epoch_loss,
        "accuracy": epoch_acc,
        "recall_macro": epoch_recall_macro,
        "f1_macro": epoch_f1_macro,
        "targets": all_targets,
        "preds": all_preds,
        "paths": all_paths
    }


def save_training_curves(history, save_dir):
    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training / Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(save_dir) / "curve_loss.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="train_acc")
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training / Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(save_dir) / "curve_accuracy.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_f1"], label="train_f1_macro")
    plt.plot(epochs, history["val_f1"], label="val_f1_macro")
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.title("Training / Validation Macro F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(save_dir) / "curve_f1_macro.png", dpi=200)
    plt.close()


def save_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig_size = max(8, min(18, len(class_names) * 0.45))
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90, fontsize=7)
    plt.yticks(tick_marks, class_names, fontsize=7)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def write_epoch_log_csv(history, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,train_acc,train_recall_macro,train_f1_macro,val_loss,val_acc,val_recall_macro,val_f1_macro\n")
        n = len(history["train_loss"])
        for i in range(n):
            f.write(
                f"{i+1},"
                f"{history['train_loss'][i]:.6f},"
                f"{history['train_acc'][i]:.6f},"
                f"{history['train_recall'][i]:.6f},"
                f"{history['train_f1'][i]:.6f},"
                f"{history['val_loss'][i]:.6f},"
                f"{history['val_acc'][i]:.6f},"
                f"{history['val_recall'][i]:.6f},"
                f"{history['val_f1'][i]:.6f}\n"
            )


def write_prediction_csv(paths, y_true, y_pred, class_names, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("image_path,true_label,true_class,pred_label,pred_class,correct\n")
        for p, t, pred in zip(paths, y_true, y_pred):
            correct = int(t == pred)
            f.write(f"{p},{t},{class_names[t]},{pred},{class_names[pred]},{correct}\n")


def train_single_model(args, model_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n========== Training {model_name} ==========")
    print(f"Device: {device}")

    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader, class_names, num_classes = make_dataloaders(
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        allow_hflip=args.allow_hflip,
        pretrained=args.pretrained,
        noise_level=args.noise_level,
        contrast_factor=args.contrast_factor
    )

    run_name = f"{model_name}_B_medium_noise_medium_low_contrast"
    save_dir = Path(args.output_root) / run_name

    # 删除该模型旧结果，防止重复混淆
    remove_dir_if_exists(save_dir)
    ensure_dir(save_dir)
    ensure_dir(save_dir / "weights")

    save_txt(class_names, save_dir / "class_names.txt")

    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=args.pretrained)
    model = model.to(device)

    class_weights, class_counts = compute_class_weights(train_dataset, num_classes)
    save_json(
        {
            "class_names": class_names,
            "class_counts_train_clean_base": {class_names[i]: int(class_counts[i]) for i in range(len(class_names))},
            "training_set": "B_clean_plus_one_medium_noise_and_one_medium_low_contrast_combined_version",
            "noise_level": args.noise_level,
            "contrast_factor": args.contrast_factor,
            "dataset_multiplier": 2
        },
        save_dir / "train_class_distribution.json"
    )

    if args.use_class_weights:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(1, args.scheduler_patience),
    )

    scaler = torch.cuda.amp.GradScaler() if (device.type == "cuda" and args.use_amp) else None

    history = {
        "train_loss": [],
        "train_acc": [],
        "train_recall": [],
        "train_f1": [],
        "val_loss": [],
        "val_acc": [],
        "val_recall": [],
        "val_f1": []
    }

    best_state = None
    best_epoch = -1
    best_val_f1 = -1.0
    patience_counter = 0

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            train=True
        )

        val_metrics = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            scaler=None,
            train=False
        )

        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["train_recall"].append(train_metrics["recall_macro"])
        history["train_f1"].append(train_metrics["f1_macro"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_recall"].append(val_metrics["recall_macro"])
        history["val_f1"].append(val_metrics["f1_macro"])

        scheduler.step(val_metrics["f1_macro"])

        print(
            f"Epoch [{epoch:03d}/{args.epochs}] | "
            f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.4f} | Train F1: {train_metrics['f1_macro']:.4f} || "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | Val F1: {val_metrics['f1_macro']:.4f}"
        )

        torch.save(model.state_dict(), save_dir / "weights" / "last_model.pth")

        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_dir / "weights" / "best_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= args.early_stop_patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    elapsed = time.time() - start_time
    print(f"Training finished in {elapsed / 60:.2f} minutes.")

    write_epoch_log_csv(history, save_dir / "epoch_log.csv")
    save_training_curves(history, save_dir)

    model.load_state_dict(best_state)
    model.eval()

    val_best_metrics = run_one_epoch(
        model=model,
        loader=val_loader,
        criterion=criterion,
        optimizer=None,
        device=device,
        scaler=None,
        train=False
    )

    test_metrics = run_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        optimizer=None,
        device=device,
        scaler=None,
        train=False
    )

    val_report = classification_report(
        val_best_metrics["targets"],
        val_best_metrics["preds"],
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )
    test_report = classification_report(
        test_metrics["targets"],
        test_metrics["preds"],
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    save_json(val_report, save_dir / "val_classification_report.json")
    save_json(test_report, save_dir / "test_classification_report.json")

    write_prediction_csv(
        test_metrics["paths"],
        test_metrics["targets"],
        test_metrics["preds"],
        class_names,
        save_dir / "test_predictions.csv"
    )

    save_confusion_matrix(
        test_metrics["targets"],
        test_metrics["preds"],
        class_names,
        save_dir / "test_confusion_matrix.png"
    )

    summary = {
        "run_name": run_name,
        "model_name": model_name,
        "training_set": "B_clean_plus_one_medium_noise_and_one_medium_low_contrast_combined_version",
        "data_root": str(args.data_root),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "best_val_f1_macro": float(best_val_f1),
        "final_val_accuracy": float(val_best_metrics["accuracy"]),
        "final_val_recall_macro": float(val_best_metrics["recall_macro"]),
        "final_val_f1_macro": float(val_best_metrics["f1_macro"]),
        "final_test_accuracy": float(test_metrics["accuracy"]),
        "final_test_recall_macro": float(test_metrics["recall_macro"]),
        "final_test_f1_macro": float(test_metrics["f1_macro"]),
        "optimizer": "SGD",
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "use_pretrained": args.pretrained,
        "use_class_weights": args.use_class_weights,
        "allow_hflip": args.allow_hflip,
        "noise_level": args.noise_level,
        "contrast_factor": args.contrast_factor,
        "elapsed_minutes": elapsed / 60.0,
        "num_classes": len(class_names),
        "device": str(device)
    }
    save_json(summary, save_dir / "summary.json")

    print("\n----- Final Results -----")
    print(f"Model: {model_name}")
    print(f"Best epoch: {best_epoch}")
    print(f"Val Accuracy: {val_best_metrics['accuracy']:.4f}")
    print(f"Val Recall(macro): {val_best_metrics['recall_macro']:.4f}")
    print(f"Val F1(macro): {val_best_metrics['f1_macro']:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Recall(macro): {test_metrics['recall_macro']:.4f}")
    print(f"Test F1(macro): {test_metrics['f1_macro']:.4f}")
    print(f"Saved to: {save_dir}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="TT100K Training Set B baseline training: clean + one medium-noise-and-medium-low-contrast supplementary set")
    parser.add_argument("--data_root", type=str, default="tt100k_classification_dataset",
                        help="dataset root containing train/ val/ test/")
    parser.add_argument("--output_root", type=str, default="runs_baseline_B_medium_noise_medium_low_contrast",
                        help="where to save outputs")
    parser.add_argument("--model", type=str, default="all",
                        choices=["all", "resnet18", "alexnet", "vgg16"],
                        help="which model to train")
    parser.add_argument("--image_size", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--scheduler_patience", type=int, default=3)
    parser.add_argument("--early_stop_patience", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--pretrained", action="store_true",
                        help="use ImageNet pretrained weights")
    parser.add_argument("--use_class_weights", action="store_true",
                        help="use inverse-frequency class weights in CrossEntropyLoss")
    parser.add_argument("--allow_hflip", action="store_true",
                        help="enable random horizontal flip (be careful for directional sign classes)")
    parser.add_argument("--use_amp", action="store_true",
                        help="use mixed precision training on CUDA")

    # 中等联合版本
    parser.add_argument("--noise_level", type=float, default=0.02,
                        help="medium Gaussian noise std used together with contrast change to supplement the clean train set")
    parser.add_argument("--contrast_factor", type=float, default=0.4,
                        help="medium low contrast factor used together with Gaussian noise to supplement the clean train set (<1 reduces contrast, >1 increases contrast)")

    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.output_root)

    if args.model == "all":
        all_models = ["resnet18", "alexnet", "vgg16"]
    else:
        all_models = [args.model]

    all_summaries = []
    for model_name in all_models:
        summary = train_single_model(args, model_name)
        all_summaries.append(summary)

    save_json(all_summaries, Path(args.output_root) / "all_results_summary.json")
    print("\nAll requested training runs are finished.")


if __name__ == "__main__":
    main()
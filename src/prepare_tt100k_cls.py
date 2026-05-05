import os
import re
import json
import csv
import random
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image

# =========================
# 可修改的参数
# =========================
BASE_DIR = Path(__file__).resolve().parent
PICTURE_DIR = BASE_DIR / "picture"
ANNOTATION_JSON = BASE_DIR / "annotations_all.json"
OUTPUT_DIR = BASE_DIR / "tt100k_classification_dataset"

IMAGE_SIZE = (96, 96)          # 统一裁剪后大小，适合 AlexNet / VGG / ResNet
PAD_RATIO = 0.15               # bbox 外扩比例，保留一点背景
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

MIN_SAMPLES_PER_CLASS = 3      # 少于这个数量的类别自动过滤
KEEP_TOP_K_CLASSES = None      # 如果你想只保留样本最多的前 K 个类别，比如 20，就设成 20；否则 None

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(SEED)


# =========================
# 工具函数
# =========================
def normalize_stem(name: str) -> str:
    """
    把文件名或路径统一成不带扩展名的 stem。
    比如:
    '123.jpg' -> '123'
    'train/123.jpg' -> '123'
    """
    name = str(name).replace("\\", "/")
    base = os.path.basename(name)
    stem = os.path.splitext(base)[0]
    return stem.strip()


def sanitize_class_name(name: str) -> str:
    """
    让类别名适合做文件夹名。
    """
    name = str(name).strip()
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    name = name.replace(" ", "_")
    return name


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def parse_bbox(obj):
    """
    尽量兼容多种 bbox 格式，返回 (xmin, ymin, xmax, ymax)
    """
    # 常见格式 1: obj["bbox"] = {"xmin":..., "ymin":..., "xmax":..., "ymax":...}
    if "bbox" in obj:
        bb = obj["bbox"]
        if isinstance(bb, dict):
            keys = {k.lower(): v for k, v in bb.items()}
            if all(k in keys for k in ["xmin", "ymin", "xmax", "ymax"]):
                return float(keys["xmin"]), float(keys["ymin"]), float(keys["xmax"]), float(keys["ymax"])
            if all(k in keys for k in ["x", "y", "w", "h"]):
                x, y, w, h = float(keys["x"]), float(keys["y"]), float(keys["w"]), float(keys["h"])
                return x, y, x + w, y + h
        elif isinstance(bb, (list, tuple)) and len(bb) >= 4:
            x1, y1, x2, y2 = bb[:4]
            return float(x1), float(y1), float(x2), float(y2)

    # 常见格式 2: obj 直接存 xmin, ymin, xmax, ymax
    low_keys = {k.lower(): v for k, v in obj.items()}
    if all(k in low_keys for k in ["xmin", "ymin", "xmax", "ymax"]):
        return float(low_keys["xmin"]), float(low_keys["ymin"]), float(low_keys["xmax"]), float(low_keys["ymax"])

    # 常见格式 3: obj 直接存 x, y, w, h
    if all(k in low_keys for k in ["x", "y", "w", "h"]):
        x, y, w, h = float(low_keys["x"]), float(low_keys["y"]), float(low_keys["w"]), float(low_keys["h"])
        return x, y, x + w, y + h

    # 常见格式 4: Pascal VOC 风格
    if "bndbox" in obj and isinstance(obj["bndbox"], dict):
        bb = {k.lower(): v for k, v in obj["bndbox"].items()}
        if all(k in bb for k in ["xmin", "ymin", "xmax", "ymax"]):
            return float(bb["xmin"]), float(bb["ymin"]), float(bb["xmax"]), float(bb["ymax"])

    return None


def parse_class_name(obj):
    """
    尽量兼容多种类别字段。
    """
    for key in ["category", "label", "class", "classname", "name", "type"]:
        if key in obj and obj[key] not in [None, ""]:
            return sanitize_class_name(obj[key])

    # 再试试不区分大小写
    for k, v in obj.items():
        lk = str(k).lower()
        if lk in ["category", "label", "class", "classname", "name", "type"] and v not in [None, ""]:
            return sanitize_class_name(v)

    return None


def load_annotations(annotation_path: Path):
    """
    尽量兼容 TT100K 风格标注 JSON。
    返回:
    ann_map[image_stem] = list of objects
    """
    with open(annotation_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ann_map = {}

    # TT100K 常见格式: {"imgs": {...}}
    if isinstance(data, dict) and "imgs" in data:
        imgs = data["imgs"]

        if isinstance(imgs, dict):
            for key, item in imgs.items():
                if not isinstance(item, dict):
                    continue

                image_name = None
                for field in ["path", "file_name", "filename", "name", "image"]:
                    if field in item:
                        image_name = item[field]
                        break

                if image_name is None:
                    image_name = key

                stem = normalize_stem(image_name)

                objects = None
                for field in ["objects", "labels", "annotations"]:
                    if field in item and isinstance(item[field], list):
                        objects = item[field]
                        break

                if objects is None:
                    objects = []

                ann_map[stem] = objects

        elif isinstance(imgs, list):
            for item in imgs:
                if not isinstance(item, dict):
                    continue
                image_name = None
                for field in ["path", "file_name", "filename", "name", "image", "id"]:
                    if field in item:
                        image_name = item[field]
                        break
                if image_name is None:
                    continue

                stem = normalize_stem(image_name)

                objects = None
                for field in ["objects", "labels", "annotations"]:
                    if field in item and isinstance(item[field], list):
                        objects = item[field]
                        break
                if objects is None:
                    objects = []

                ann_map[stem] = objects

    # 另一种可能：顶层直接是 list
    elif isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            image_name = None
            for field in ["path", "file_name", "filename", "name", "image", "id"]:
                if field in item:
                    image_name = item[field]
                    break
            if image_name is None:
                continue

            stem = normalize_stem(image_name)

            objects = None
            for field in ["objects", "labels", "annotations"]:
                if field in item and isinstance(item[field], list):
                    objects = item[field]
                    break
            if objects is None:
                objects = []

            ann_map[stem] = objects

    # 再兜底：如果顶层是 dict，但不是 imgs，而是 image_name -> info
    elif isinstance(data, dict):
        for key, item in data.items():
            if not isinstance(item, dict):
                continue
            image_name = None
            for field in ["path", "file_name", "filename", "name", "image"]:
                if field in item:
                    image_name = item[field]
                    break
            if image_name is None:
                image_name = key

            stem = normalize_stem(image_name)

            objects = None
            for field in ["objects", "labels", "annotations"]:
                if field in item and isinstance(item[field], list):
                    objects = item[field]
                    break
            if objects is None:
                objects = []

            ann_map[stem] = objects

    return ann_map


def collect_picture_files(picture_dir: Path):
    """
    收集 picture 文件夹中的所有图片。
    返回:
    img_map[stem] = Path
    """
    img_map = {}
    for p in picture_dir.iterdir():
        if p.is_file() and p.suffix.lower() in VALID_EXTS:
            stem = normalize_stem(p.name)
            img_map[stem] = p
    return img_map


def crop_with_padding(img: Image.Image, bbox, pad_ratio=0.15):
    """
    根据 bbox 裁剪，并在四周留一点 padding。
    """
    x1, y1, x2, y2 = bbox
    w, h = img.size

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio

    nx1 = max(0, int(round(x1 - pad_x)))
    ny1 = max(0, int(round(y1 - pad_y)))
    nx2 = min(w, int(round(x2 + pad_x)))
    ny2 = min(h, int(round(y2 + pad_y)))

    if nx2 <= nx1 or ny2 <= ny1:
        return None

    return img.crop((nx1, ny1, nx2, ny2))


def get_split_counts(n, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    """
    对每个类别进行切分。
    对小样本类别做保护，尽量保证 train/val/test 都有样本。
    """
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 1, 0
    if n == 3:
        return 1, 1, 1
    if n == 4:
        return 2, 1, 1
    if n == 5:
        return 3, 1, 1

    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    n_test = n - n_train - n_val

    # 至少保证 val/test 各 1 个
    if n_val < 1:
        n_val = 1
    if n_test < 1:
        n_test = 1

    n_train = n - n_val - n_test

    # train 至少 1
    if n_train < 1:
        n_train = 1
        remaining = n - n_train
        n_val = max(1, remaining // 2)
        n_test = n - n_train - n_val

    return n_train, n_val, n_test


# =========================
# 主流程
# =========================
def main():
    if not PICTURE_DIR.exists():
        raise FileNotFoundError(f"找不到图片文件夹: {PICTURE_DIR}")
    if not ANNOTATION_JSON.exists():
        raise FileNotFoundError(f"找不到标注文件: {ANNOTATION_JSON}")

    print("1) 读取图片列表...")
    img_map = collect_picture_files(PICTURE_DIR)
    print(f"   picture 文件夹中共找到 {len(img_map)} 张图片")

    print("2) 读取 annotations_all.json...")
    ann_map = load_annotations(ANNOTATION_JSON)
    print(f"   标注中共解析到 {len(ann_map)} 张图的信息")

    print("3) 收集可裁剪样本...")
    candidates = []
    missing_annotation = []
    unreadable_images = []

    for stem, img_path in img_map.items():
        if stem not in ann_map:
            missing_annotation.append(stem)
            continue

        objects = ann_map[stem]
        if not isinstance(objects, list):
            continue

        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                width, height = img.size

                for idx, obj in enumerate(objects):
                    cls_name = parse_class_name(obj)
                    bbox = parse_bbox(obj)

                    if cls_name is None or bbox is None:
                        continue

                    x1, y1, x2, y2 = bbox

                    # bbox 合法性简单检查
                    if x2 <= x1 or y2 <= y1:
                        continue
                    if x1 >= width or y1 >= height or x2 <= 0 or y2 <= 0:
                        continue

                    candidates.append({
                        "image_stem": stem,
                        "image_path": str(img_path),
                        "class_name": cls_name,
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "obj_index": idx
                    })

        except Exception:
            unreadable_images.append(stem)

    print(f"   共收集到 {len(candidates)} 个可用交通标志样本")
    print(f"   缺少标注的图片数: {len(missing_annotation)}")
    print(f"   无法读取的图片数: {len(unreadable_images)}")

    if len(candidates) == 0:
        raise RuntimeError("没有收集到任何可用样本，请检查 JSON 标注格式是否与你的 annotations_all.json 一致。")

    # 统计类别数量
    class_counter = Counter(item["class_name"] for item in candidates)

    # 过滤小样本类别
    valid_classes = {cls for cls, cnt in class_counter.items() if cnt >= MIN_SAMPLES_PER_CLASS}

    if KEEP_TOP_K_CLASSES is not None:
        top_classes = {cls for cls, _ in class_counter.most_common(KEEP_TOP_K_CLASSES)}
        valid_classes = valid_classes.intersection(top_classes)

    filtered_candidates = [x for x in candidates if x["class_name"] in valid_classes]
    filtered_counter = Counter(item["class_name"] for item in filtered_candidates)

    print(f"4) 过滤后保留类别数: {len(filtered_counter)}")
    print(f"   过滤后样本数: {len(filtered_candidates)}")

    if len(filtered_candidates) == 0:
        raise RuntimeError("过滤后没有剩余样本。你可以尝试把 MIN_SAMPLES_PER_CLASS 调小，例如改成 2。")

    # 按类别分组
    grouped = defaultdict(list)
    for item in filtered_candidates:
        grouped[item["class_name"]].append(item)

    # 划分 train / val / test
    split_records = []
    for cls_name, items in grouped.items():
        random.shuffle(items)
        n = len(items)
        n_train, n_val, n_test = get_split_counts(n, TRAIN_RATIO, VAL_RATIO, TEST_RATIO)

        train_items = items[:n_train]
        val_items = items[n_train:n_train + n_val]
        test_items = items[n_train + n_val:n_train + n_val + n_test]

        for x in train_items:
            x["split"] = "train"
            split_records.append(x)
        for x in val_items:
            x["split"] = "val"
            split_records.append(x)
        for x in test_items:
            x["split"] = "test"
            split_records.append(x)

    # 创建输出目录
    ensure_dir(OUTPUT_DIR)
    for split in ["train", "val", "test"]:
        ensure_dir(OUTPUT_DIR / split)

    # 写出裁剪后的图片
    print("5) 开始裁剪并保存图片...")
    metadata_rows = []
    saved_count = 0

    split_class_count = defaultdict(lambda: defaultdict(int))

    # 为了避免重名
    global_index = 0

    # 重新按图片打开，避免重复读取太多次也可以接受；这里直接逐条处理
    for item in split_records:
        img_path = Path(item["image_path"])
        cls_name = item["class_name"]
        split = item["split"]
        bbox = item["bbox"]
        obj_index = item["obj_index"]
        stem = item["image_stem"]

        class_dir = OUTPUT_DIR / split / cls_name
        ensure_dir(class_dir)

        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                cropped = crop_with_padding(img, bbox, PAD_RATIO)
                if cropped is None:
                    continue

                resized = cropped.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)

                filename = f"{stem}_obj{obj_index}_{global_index}.jpg"
                save_path = class_dir / filename
                resized.save(save_path, quality=95)

                metadata_rows.append([
                    stem,
                    str(img_path),
                    cls_name,
                    split,
                    bbox[0], bbox[1], bbox[2], bbox[3],
                    str(save_path)
                ])

                split_class_count[split][cls_name] += 1
                saved_count += 1
                global_index += 1

        except Exception as e:
            print(f"   跳过失败样本: {img_path.name}, error={e}")

    print(f"   成功保存 {saved_count} 张裁剪后的分类图片")

    # 写 metadata
    metadata_csv = OUTPUT_DIR / "crop_metadata.csv"
    with open(metadata_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_stem", "original_image_path", "class_name", "split",
            "xmin", "ymin", "xmax", "ymax", "saved_crop_path"
        ])
        writer.writerows(metadata_rows)

    # 写每个类别在每个 split 下的数量
    summary_csv = OUTPUT_DIR / "split_summary.csv"
    all_classes = sorted(set(filtered_counter.keys()))
    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "train_count", "val_count", "test_count", "total"])
        for cls_name in all_classes:
            tr = split_class_count["train"].get(cls_name, 0)
            va = split_class_count["val"].get(cls_name, 0)
            te = split_class_count["test"].get(cls_name, 0)
            writer.writerow([cls_name, tr, va, te, tr + va + te])

    # 写整体统计信息
    stats = {
        "picture_dir": str(PICTURE_DIR),
        "annotation_json": str(ANNOTATION_JSON),
        "output_dir": str(OUTPUT_DIR),
        "image_size": IMAGE_SIZE,
        "pad_ratio": PAD_RATIO,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "min_samples_per_class": MIN_SAMPLES_PER_CLASS,
        "keep_top_k_classes": KEEP_TOP_K_CLASSES,
        "input_image_count": len(img_map),
        "candidate_object_count": len(candidates),
        "filtered_object_count": len(filtered_candidates),
        "saved_crop_count": saved_count,
        "class_count_after_filter": len(filtered_counter),
        "missing_annotation_count": len(missing_annotation),
        "unreadable_images_count": len(unreadable_images)
    }

    stats_json = OUTPUT_DIR / "dataset_stats.json"
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n处理完成。")
    print(f"输出目录: {OUTPUT_DIR}")
    print("目录结构示例：")
    print("tt100k_classification_dataset/")
    print("  train/")
    print("    类别1/")
    print("    类别2/")
    print("  val/")
    print("  test/")
    print("  crop_metadata.csv")
    print("  split_summary.csv")
    print("  dataset_stats.json")

    if missing_annotation:
        print("\n以下图片在 annotations_all.json 中没有找到对应标注（仅显示前20个）：")
        print(missing_annotation[:20])


if __name__ == "__main__":
    main()
import os
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# =========================
# 可修改参数
# =========================
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "DAY_Light_test"
OUTPUT_DIR = INPUT_DIR / "crops"
RESIZED_DIR = OUTPUT_DIR / "resized_96"

IMAGE_SIZE = (96, 96)   # 与你训练模型一致
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WINDOW_NAME = "Select Traffic Sign ROI - ENTER confirm / ESC cancel / q next image"

# 是否同时保存原始裁剪图和 resize 后的小图
SAVE_ORIGINAL_CROP = True
SAVE_RESIZED_CROP = True


# =========================
# 工具函数
# =========================
def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def collect_images(folder: Path):
    images = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in VALID_EXTS:
            images.append(p)
    return images


def save_metadata(rows, csv_path: Path):
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "source_image",
            "crop_index",
            "xmin",
            "ymin",
            "width",
            "height",
            "original_crop_path",
            "resized_crop_path"
        ])
        writer.writerows(rows)


def pil_resize_and_save(src_path: Path, dst_path: Path, image_size=(96, 96)):
    with Image.open(src_path) as img:
        img = img.convert("RGB")
        resized = img.resize(image_size, Image.Resampling.LANCZOS)
        resized.save(dst_path, quality=95)


def cv_imread_unicode(file_path: Path):
    """
    解决 Windows 下 cv2.imread 不能读取中文路径的问题
    """
    data = np.fromfile(str(file_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def cv_imwrite_unicode(file_path: Path, image):
    """
    解决 Windows 下 cv2.imwrite 不能写入中文路径的问题
    """
    ext = file_path.suffix if file_path.suffix else ".png"
    success, encoded_img = cv2.imencode(ext, image)
    if success:
        encoded_img.tofile(str(file_path))
    return success


# =========================
# 主流程
# =========================
def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"找不到文件夹: {INPUT_DIR}")

    ensure_dir(OUTPUT_DIR)
    ensure_dir(RESIZED_DIR)

    image_paths = collect_images(INPUT_DIR)
    if len(image_paths) == 0:
        raise RuntimeError(f"在 {INPUT_DIR} 中没有找到图片")

    print(f"共找到 {len(image_paths)} 张图片")
    print("操作说明：")
    print("1. 每张图会弹出窗口")
    print("2. 用鼠标框选你想测试的交通标志")
    print("3. 选完一个后按 ENTER 或 SPACE 确认")
    print("4. 如果当前框选不要了，按 ESC 取消当前框")
    print("5. 一张图可重复框多个标志")
    print("6. 当前图片选完后，按 q 进入下一张图")
    print("7. 关闭窗口也会结束当前图片")
    print()

    metadata_rows = []

    for img_path in image_paths:
        print(f"\n正在处理: {img_path.name}")

        image = cv_imread_unicode(img_path)
        if image is None:
            print(f"  无法读取，跳过: {img_path.name}")
            continue

        display = image.copy()
        crop_index = 1

        while True:
            roi = cv2.selectROI(WINDOW_NAME, display, showCrosshair=True, fromCenter=False)
            x, y, w, h = roi

            # 如果没有框选，结束当前图片
            if w == 0 or h == 0:
                print(f"  {img_path.name} 当前图片结束")
                break

            # 取出 crop
            crop = image[int(y):int(y+h), int(x):int(x+w)]
            if crop.size == 0:
                print("  当前 crop 无效，跳过")
                continue

            stem = img_path.stem
            crop_name = f"{stem}_sign{crop_index}.png"

            original_crop_path = OUTPUT_DIR / crop_name
            resized_crop_path = RESIZED_DIR / crop_name

            if SAVE_ORIGINAL_CROP:
                cv_imwrite_unicode(original_crop_path, crop)

            if SAVE_RESIZED_CROP:
                if SAVE_ORIGINAL_CROP:
                    pil_resize_and_save(original_crop_path, resized_crop_path, IMAGE_SIZE)
                else:
                    temp_path = OUTPUT_DIR / f"__temp_{crop_name}"
                    cv_imwrite_unicode(temp_path, crop)
                    pil_resize_and_save(temp_path, resized_crop_path, IMAGE_SIZE)
                    if temp_path.exists():
                        temp_path.unlink()

            metadata_rows.append([
                img_path.name,
                crop_index,
                int(x),
                int(y),
                int(w),
                int(h),
                str(original_crop_path) if SAVE_ORIGINAL_CROP else "",
                str(resized_crop_path) if SAVE_RESIZED_CROP else ""
            ])

            print(f"  已保存: {crop_name}")

            # 在 display 上画框，便于你知道哪些已经裁过
            cv2.rectangle(display, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)
            cv2.putText(
                display,
                f"sign{crop_index}",
                (int(x), max(20, int(y) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            crop_index += 1

            # 让你决定继续裁这一张，还是下一张
            print("  按 q 进入下一张；按其它键继续框选这一张")
            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                print(f"  结束当前图片: {img_path.name}")
                break

        cv2.destroyAllWindows()

    metadata_csv = OUTPUT_DIR / "crop_metadata.csv"
    save_metadata(metadata_rows, metadata_csv)

    print("\n全部完成。")
    print(f"原始裁剪图保存在: {OUTPUT_DIR}")
    print(f"96x96 小图保存在: {RESIZED_DIR}")
    print(f"metadata 保存在: {metadata_csv}")


if __name__ == "__main__":
    main()
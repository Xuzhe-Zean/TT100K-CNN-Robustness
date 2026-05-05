from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


# =========================================================
# 1. 路径设置
# =========================================================
ROOT = Path("../../runs_robustness_all_versions")

CLEAN_MODEL = "vgg16_A_clean"
OPT_MODEL = "vgg16_D_low_noise_low_contrast"

# 这里默认使用 accuracy 版本，更适合后面 safe region / deployment discussion
METRIC_NAME = "accuracy"

CLEAN_IMG = ROOT / CLEAN_MODEL / f"{CLEAN_MODEL}_{METRIC_NAME}_surface_contour.png"
OPT_IMG = ROOT / OPT_MODEL / f"{OPT_MODEL}_{METRIC_NAME}_surface_contour.png"

OUTPUT_DIR = ROOT / "paper_ready_figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SURFACE_PAIR_OUT = OUTPUT_DIR / "surface_pair_vgg16_accuracy.png"
CONTOUR_OUT = OUTPUT_DIR / "contour_vgg16_optimised_accuracy.png"


# =========================================================
# 2. 字体
# =========================================================
def load_font(size=28):
    candidates = [
        "arial.ttf",
        "calibri.ttf",
        "msyh.ttc",
        "simhei.ttf",
        "simsun.ttc",
    ]
    for f in candidates:
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            continue
    return ImageFont.load_default()


# =========================================================
# 3. 裁切函数
# =========================================================
def crop_surface_and_contour(img_path):
    """
    假设图像是左右两部分：
    左边 = surface
    右边 = contour
    """
    if not img_path.exists():
        raise FileNotFoundError(f"Cannot find file: {img_path.resolve()}")

    img = Image.open(img_path).convert("RGB")
    w, h = img.size

    left = img.crop((0, 0, w // 2, h))
    right = img.crop((w // 2, 0, w, h))
    return left, right


# =========================================================
# 4. 去白边（简单版）
# =========================================================
def trim_white_border(img, bg_threshold=245):
    bg = Image.new(img.mode, img.size, (255, 255, 255))
    diff = Image.eval(ImageChops_difference(img, bg), lambda x: x)
    bbox = diff.getbbox()
    if bbox:
        return img.crop(bbox)
    return img


def ImageChops_difference(img1, img2):
    from PIL import ImageChops
    return ImageChops.difference(img1, img2)


# =========================================================
# 5. 拼接 surface pair
# =========================================================
def make_surface_pair(clean_surface, opt_surface, output_path):
    # 统一尺寸
    target_h = max(clean_surface.height, opt_surface.height)
    clean_surface = resize_to_height(clean_surface, target_h)
    opt_surface = resize_to_height(opt_surface, target_h)

    margin = 40
    gap = 40
    title_h = 70
    label_h = 50
    caption_h = 30

    canvas_w = clean_surface.width + opt_surface.width + gap + margin * 2
    canvas_h = title_h + target_h + label_h + caption_h + margin * 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    title_font = load_font(34)
    label_font = load_font(24)

    # 总标题
    title = "Representative Two-Dimensional Robustness Surfaces"
    draw_centered_text(draw, (0, 15, canvas_w, 15 + title_h), title, title_font)

    y_img = margin + title_h
    x1 = margin
    x2 = margin + clean_surface.width + gap

    canvas.paste(clean_surface, (x1, y_img))
    canvas.paste(opt_surface, (x2, y_img))

    # 子图标题
    draw_centered_text(
        draw,
        (x1, y_img + target_h + 5, x1 + clean_surface.width, y_img + target_h + 5 + label_h),
        "(a) Representative clean model",
        label_font
    )
    draw_centered_text(
        draw,
        (x2, y_img + target_h + 5, x2 + opt_surface.width, y_img + target_h + 5 + label_h),
        "(b) Representative optimised model",
        label_font
    )

    canvas.save(output_path, dpi=(300, 300))
    print(f"Saved: {output_path.resolve()}")


# =========================================================
# 6. resize helper
# =========================================================
def resize_to_height(img, target_h):
    w, h = img.size
    new_w = int(w * target_h / h)
    return img.resize((new_w, target_h), Image.LANCZOS)


# =========================================================
# 7. 画居中文字
# =========================================================
def draw_centered_text(draw, box, text, font, fill=(20, 20, 20)):
    x1, y1, x2, y2 = box
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = x1 + (x2 - x1 - tw) / 2
    ty = y1 + (y2 - y1 - th) / 2
    draw.text((tx, ty), text, font=font, fill=fill)


# =========================================================
# 8. 主程序
# =========================================================
def main():
    clean_surface, clean_contour = crop_surface_and_contour(CLEAN_IMG)
    opt_surface, opt_contour = crop_surface_and_contour(OPT_IMG)

    # 生成 surface pair
    make_surface_pair(clean_surface, opt_surface, SURFACE_PAIR_OUT)

    # 直接保存 optimised contour
    opt_contour.save(CONTOUR_OUT, dpi=(300, 300))
    print(f"Saved: {CONTOUR_OUT.resolve()}")

    print("\nDone.")
    print("Recommended LaTeX files:")
    print(f"1) {SURFACE_PAIR_OUT.name}")
    print(f"2) {CONTOUR_OUT.name}")


if __name__ == "__main__":
    main()
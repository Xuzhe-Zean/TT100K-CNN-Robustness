import os
from PIL import Image, ImageDraw, ImageFont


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


def text_size(draw, text, font):
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=5, align="center")
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered_text(draw, box, text, font, fill=(20, 20, 20)):
    x1, y1, x2, y2 = box
    tw, th = text_size(draw, text, font)
    tx = x1 + (x2 - x1 - tw) / 2
    ty = y1 + (y2 - y1 - th) / 2
    draw.multiline_text((tx, ty), text, font=font, fill=fill, spacing=5, align="center")


def draw_box(draw, box, fill_color=(248, 248, 248), outline_color=(85, 85, 85), radius=20, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill_color, outline=outline_color, width=width)


def draw_arrow(draw, start, end, color=(75, 75, 75), width=5, head=16):
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=color, width=width)

    import math
    angle = math.atan2(y2 - y1, x2 - x1)
    left = (
        x2 - head * math.cos(angle) + head * 0.55 * math.sin(angle),
        y2 - head * math.sin(angle) - head * 0.55 * math.cos(angle)
    )
    right = (
        x2 - head * math.cos(angle) - head * 0.55 * math.sin(angle),
        y2 - head * math.sin(angle) + head * 0.55 * math.cos(angle)
    )
    draw.polygon([end, left, right], fill=color)


def draw_module_label(draw, box, text, font, fill=(35, 35, 35)):
    x1, y1, x2, y2 = box
    label_box = (x1 + 12, y2 - 50, x2 - 12, y2 - 10)
    draw_centered_text(draw, label_box, text, font, fill=fill)


def draw_scene_module(draw, box, font):
    draw_box(draw, box)
    x1, y1, x2, y2 = box

    ix1, iy1, ix2, iy2 = x1 + 24, y1 + 20, x2 - 24, y2 - 62
    draw.rectangle((ix1, iy1, ix2, iy2), outline=(155, 155, 155), width=2)
    draw.line(
        (ix1 + 16, iy2 - 18,
         ix1 + 70, iy1 + 55,
         ix1 + 130, iy2 - 28,
         ix1 + 200, iy1 + 38,
         ix2 - 16, iy2 - 12),
        fill=(160, 160, 160), width=2
    )
    draw.ellipse((ix2 - 48, iy1 + 18, ix2 - 20, iy1 + 46), outline=(160, 160, 160), width=2)

    draw_module_label(draw, box, "Real road scene screenshot", font)


def draw_crop_module(draw, box, font, small_font):
    draw_box(draw, box)
    x1, y1, x2, y2 = box

    crop_w, crop_h = 70, 70
    gap = 24
    total_w = crop_w * 3 + gap * 2
    start_x = x1 + (x2 - x1 - total_w) / 2
    start_y = y1 + 28
    colors = [(210, 220, 235), (220, 230, 218), (235, 225, 205)]
    labels = ["crop 1", "crop 2", "crop 3"]

    for i in range(3):
        cx1 = start_x + i * (crop_w + gap)
        cy1 = start_y
        cx2 = cx1 + crop_w
        cy2 = cy1 + crop_h
        draw.rectangle((cx1, cy1, cx2, cy2), fill=colors[i], outline=(120, 120, 120), width=2)
        draw_centered_text(draw, (cx1 - 8, cy2 + 10, cx2 + 8, cy2 + 34), labels[i], small_font)

    draw_module_label(draw, box, "Manual crop of traffic signs", font)


def draw_resize_module(draw, box, font):
    draw_box(draw, box)
    x1, y1, x2, y2 = box

    before_box = (x1 + 36, y1 + 34, x1 + 106, y1 + 104)
    after_box = (x1 + 220, y1 + 28, x1 + 330, y1 + 138)

    draw.rectangle(before_box, outline=(135, 135, 135), width=2)
    draw_arrow(draw, (x1 + 125, y1 + 69), (x1 + 200, y1 + 69), width=3, head=10)
    draw.rectangle(after_box, outline=(78, 100, 150), width=3)
    draw_centered_text(draw, after_box, "96×96", font, fill=(45, 70, 130))

    draw_module_label(draw, box, "Resize and preprocessing", font)


def draw_model_module(draw, box, font, small_font):
    draw_box(draw, box)
    x1, y1, x2, y2 = box

    entries = [
        ("ResNet18 variants", (210, 220, 235)),
        ("AlexNet variants", (232, 220, 226)),
        ("VGG16 variants", (217, 229, 216)),
    ]

    sx1 = x1 + 26
    sx2 = x2 - 26
    yy = y1 + 20
    h = 46
    gap = 14

    for text, fc in entries:
        box_i = (sx1, yy, sx2, yy + h)
        draw.rounded_rectangle(box_i, radius=12, fill=fc, outline=(130, 130, 130), width=2)
        draw_centered_text(draw, box_i, text, small_font)
        yy += h + gap

    draw_module_label(draw, box, "Multi-model prediction", font)


def draw_result_module(draw, box, font, small_font):
    draw_box(draw, box)
    x1, y1, x2, y2 = box

    # 预留更大的底部标题空间，避免正文和标题重叠
    content_top = y1 + 18
    content_bottom = y2 - 95

    # 分隔线稍微右移一点，让左边文字更宽松
    divider_x = x1 + 335
    draw.line((divider_x, content_top + 6, divider_x, content_bottom - 6),
              fill=(175, 175, 175), width=2)

    # -------- 左侧文字区域 --------
    left_x = x1 + 22
    yy = content_top + 2
    line_gap = 26

    left_lines = [
        "Case image",
        "↓",
        "Predictions from multiple",
        "model versions",
        "↓",
        "Compare correct / incorrect outputs",
        "↓",
        "Summarise robustness differences"
    ]

    for line in left_lines:
        draw.text((left_x, yy), line, font=small_font, fill=(38, 38, 38))
        yy += line_gap

    # -------- 右侧表格区域 --------
    tx1 = divider_x + 26
    ty1 = content_top
    cell_w1 = 88
    cell_w2 = 88
    cell_h = 34

    headers = ["Model", "Pred."]
    for c, text in enumerate(headers):
        if c == 0:
            cell = (tx1, ty1, tx1 + cell_w1, ty1 + cell_h)
        else:
            cell = (tx1 + cell_w1, ty1, tx1 + cell_w1 + cell_w2, ty1 + cell_h)
        draw.rectangle(cell, outline=(135, 135, 135), width=1)
        draw_centered_text(draw, cell, text, small_font)

    rows = [("A", "✓"), ("B", "✓"), ("C", "✗")]
    for i, (m, p) in enumerate(rows):
        yrow = ty1 + (i + 1) * cell_h
        cell1 = (tx1, yrow, tx1 + cell_w1, yrow + cell_h)
        cell2 = (tx1 + cell_w1, yrow, tx1 + cell_w1 + cell_w2, yrow + cell_h)
        draw.rectangle(cell1, outline=(135, 135, 135), width=1)
        draw.rectangle(cell2, outline=(135, 135, 135), width=1)
        draw_centered_text(draw, cell1, m, small_font)
        draw_centered_text(draw, cell2, p, small_font)

    # -------- 右下角说明条 --------
    tag_box = (divider_x + 24, content_bottom - 52, x2 - 24, content_bottom - 4)
    draw.rounded_rectangle(tag_box, radius=10, fill=(245, 245, 245),
                           outline=(160, 160, 160), width=1)
    draw_centered_text(draw, tag_box, "Version-level comparison", small_font)

    # -------- 模块标题 --------
    draw_module_label(draw, box, "Result comparison and analysis", font)


def main():
    W, H = 1900, 1300
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    title_font = load_font(42)
    box_font = load_font(26)
    small_font = load_font(21)
    footer_font = load_font(20)

    title = "Pipeline of the Real-Scene Case Study"
    tw, th = text_size(draw, title, title_font)
    draw.text(((W - tw) / 2, 30), title, font=title_font, fill=(10, 10, 10))

    # 第一行
    top_y = 150
    box_w = 420
    box_h = 250
    gap = 70

    scene_box = (90, top_y, 90 + box_w, top_y + box_h)
    crop_box = (scene_box[2] + gap, top_y, scene_box[2] + gap + box_w, top_y + box_h)
    resize_box = (crop_box[2] + gap, top_y, crop_box[2] + gap + box_w, top_y + box_h)

    # 第二行
    bottom_y = 560
    model_box = (280, bottom_y, 280 + 520, bottom_y + 270)

    # 进一步放大最后一个模块
    result_box = (880, bottom_y - 35, 880 + 860, bottom_y - 35 + 390)

    draw_scene_module(draw, scene_box, box_font)
    draw_crop_module(draw, crop_box, box_font, small_font)
    draw_resize_module(draw, resize_box, box_font)
    draw_model_module(draw, model_box, box_font, small_font)
    draw_result_module(draw, result_box, box_font, small_font)

    def mid_right(b): return (b[2], (b[1] + b[3]) // 2)
    def mid_left(b): return (b[0], (b[1] + b[3]) // 2)
    def mid_bottom(b): return ((b[0] + b[2]) // 2, b[3])
    def mid_top(b): return ((b[0] + b[2]) // 2, b[1])

    # 第一行箭头
    draw_arrow(draw, mid_right(scene_box), mid_left(crop_box))
    draw_arrow(draw, mid_right(crop_box), mid_left(resize_box))

    # 从第一行到第二行
    draw_arrow(draw, mid_bottom(resize_box), mid_top(model_box))

    # 第二行箭头
    draw_arrow(draw, mid_right(model_box), mid_left(result_box))

    footer = (
        "Real-scene case-study pipeline: realistic road-scene screenshots are manually cropped to obtain "
        "traffic sign instances, resized to the model input size, evaluated by multiple trained CNN variants, "
        "and then compared qualitatively."
    )
    draw.text((130, 1000), footer, font=footer_font, fill=(78, 78, 78))

    output_path = "../../real_scene_case_pipeline_two_rows.png"
    img.save(output_path, dpi=(300, 300))
    print("已生成图片：", os.path.abspath(output_path))


if __name__ == "__main__":
    main()
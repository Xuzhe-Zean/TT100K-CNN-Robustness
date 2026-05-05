import os
import math
from PIL import Image, ImageDraw, ImageFont


def load_font(size=28):
    """
    优先尝试 Windows 常见字体，失败则回退默认字体
    """
    font_candidates = [
        "arial.ttf",
        "calibri.ttf",
        "msyh.ttc",      # 微软雅黑
        "simhei.ttf",    # 黑体
        "simsun.ttc",    # 宋体
    ]
    for f in font_candidates:
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_centered_text(draw, box, text, font, fill=(20, 20, 20), spacing=6):
    """
    在给定矩形框中居中绘制多行文本
    """
    x1, y1, x2, y2 = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing, align="center")
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = x1 + (x2 - x1 - tw) / 2
    ty = y1 + (y2 - y1 - th) / 2
    draw.multiline_text((tx, ty), text, font=font, fill=fill, spacing=spacing, align="center")


def draw_rounded_box(draw, box, text, font, fill=(248, 248, 248), outline=(120, 120, 120),
                     radius=18, width=2, text_fill=(20, 20, 20)):
    """
    绘制圆角说明框
    """
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)
    draw_centered_text(draw, box, text, font, fill=text_fill)


def draw_arrow(draw, start, end, color=(80, 80, 80), width=3, head=12):
    """
    绘制箭头
    """
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=color, width=width)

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


def draw_rotated_text(base_image, position, text, font, angle=90, fill=(20, 20, 20), padding=10):
    """
    在主图上绘制旋转文字
    position: 旋转后图像左上角粘贴位置
    angle: 逆时针旋转角度
    """
    dummy = Image.new("RGBA", (10, 10), (255, 255, 255, 0))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    txt_img = Image.new("RGBA", (tw + 2 * padding, th + 2 * padding), (255, 255, 255, 0))
    txt_draw = ImageDraw.Draw(txt_img)
    txt_draw.text((padding, padding), text, font=font, fill=fill)

    rotated = txt_img.rotate(angle, expand=True)
    base_image.paste(rotated, position, rotated)


def main():
    # 画布大小
    W, H = 1900, 1250
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # 字体
    title_font = load_font(40)
    axis_font = load_font(28)
    label_font = load_font(22)
    note_font = load_font(24)
    small_font = load_font(20)

    # 标题
    title = "Two-Dimensional Noise--Contrast Evaluation Grid"
    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    title_w = title_bbox[2] - title_bbox[0]
    draw.text(((W - title_w) / 2, 38), title, font=title_font, fill=(10, 10, 10))

    # 坐标区域
    left = 220
    right = 1320
    top = 170
    bottom = 980

    # 坐标轴
    axis_color = (40, 40, 40)
    draw.line((left, bottom, right, bottom), fill=axis_color, width=4)   # x轴
    draw.line((left, bottom, left, top), fill=axis_color, width=4)       # y轴

    # 坐标轴箭头
    draw.polygon([(right, bottom), (right - 22, bottom - 11), (right - 22, bottom + 11)], fill=axis_color)
    draw.polygon([(left, top), (left - 11, top + 22), (left + 11, top + 22)], fill=axis_color)

    # 网格参数
    n_cols = 10
    n_rows = 8
    grid_w = right - left
    grid_h = bottom - top
    cell_w = grid_w / n_cols
    cell_h = grid_h / n_rows

    # 绘制二维难度渐变网格：左下更容易，右上更困难
    for r in range(n_rows):
        for c in range(n_cols):
            x1 = left + c * cell_w
            y1 = top + r * cell_h
            x2 = x1 + cell_w
            y2 = y1 + cell_h

            # difficulty: 左下低，右上高
            difficulty = (c / (n_cols - 1) + (n_rows - 1 - r) / (n_rows - 1)) / 2.0

            # 浅蓝 -> 浅橙 的学术风格渐变
            red = int(232 + 20 * difficulty)
            green = int(242 - 55 * difficulty)
            blue = int(250 - 95 * difficulty)
            fill = (min(red, 255), max(green, 180), max(blue, 150))

            draw.rectangle((x1, y1, x2, y2), fill=fill, outline=(190, 190, 190), width=1)

    # 画几个示例点，表示不同测试条件
    sample_points = [(2, 6), (4, 4), (7, 2), (9, 0)]
    for c, r in sample_points:
        cx = left + c * cell_w + cell_w / 2
        cy = top + r * cell_h + cell_h / 2
        rr = 8
        draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(35, 35, 35))

    # X轴标题
    x_title = "Contrast factor"
    x_bbox = draw.textbbox((0, 0), x_title, font=axis_font)
    x_w = x_bbox[2] - x_bbox[0]
    draw.text(((left + right - x_w) / 2, bottom + 58), x_title, font=axis_font, fill=(20, 20, 20))

    # Y轴标题（旋转）
    draw_rotated_text(
        img,
        position=(55, 410),
        text="Gaussian noise level",
        font=axis_font,
        angle=90,
        fill=(20, 20, 20)
    )

    # X轴刻度和说明
    draw.text((left - 10, bottom + 18), "1.0", font=label_font, fill=(20, 20, 20))
    draw.text((right - 55, bottom + 18), "0.01", font=label_font, fill=(20, 20, 20))
    draw.text((left + 5, bottom + 95), "higher contrast", font=small_font, fill=(70, 70, 70))
    draw.text((right - 155, bottom + 95), "lower contrast", font=small_font, fill=(70, 70, 70))

    # Y轴刻度和说明
    draw.text((left - 105, bottom - 12), "0.0001", font=label_font, fill=(20, 20, 20))
    draw.text((left - 58, top - 10), "1.0", font=label_font, fill=(20, 20, 20))
    draw.text((50, bottom - 90), "lower noise", font=small_font, fill=(70, 70, 70))
    draw.text((60, top + 38), "higher noise", font=small_font, fill=(70, 70, 70))

    # Easier region 标签（放左下网格内）
    easier_box = (260, 885, 500, 955)
    draw_rounded_box(draw, easier_box, "Easier region", label_font)

    # Harder region 标签（右上外侧）
    harder_box = (1410, 170, 1680, 245)
    draw_rounded_box(draw, harder_box, "Harder region", label_font)

    harder_target = (right - 0.5 * cell_w, top + 0.5 * cell_h)
    harder_start = (1410, 207)
    draw_arrow(draw, harder_start, harder_target)

    # 说明框1
    note1_box = (1400, 320, 1840, 470)
    draw_rounded_box(
        draw,
        note1_box,
        "Each cell represents one\ntest condition.",
        note_font
    )
    note1_start = (1400, 395)
    note1_target = (left + 7 * cell_w, top + 3 * cell_h)
    draw_arrow(draw, note1_start, note1_target)

    # 说明框2
    note2_box = (1360, 760, 1840, 930)
    draw_rounded_box(
        draw,
        note2_box,
        "The same held-out test set is evaluated\nover the full noise--contrast grid.",
        note_font
    )

    # 保存
    output_path = "../../perturbation_evaluation_grid_final.png"
    img.save(output_path, dpi=(300, 300))
    print("已生成图片：", os.path.abspath(output_path))


if __name__ == "__main__":
    main()
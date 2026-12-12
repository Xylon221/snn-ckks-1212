from pathlib import Path
import struct
import math
from PIL import Image, ImageDraw, ImageFont

SCALE = 2
W, H = 1400 * SCALE, 1120 * SCALE

FONT_REG_PATH = "/mnt/c/Windows/Fonts/msyh.ttc"
FONT_BOLD_PATH = "/mnt/c/Windows/Fonts/msyhbd.ttc"
FONT_MATH_PATH = "/mnt/c/Windows/Fonts/times.ttf"
FONT_MATH_ITALIC = "/mnt/c/Windows/Fonts/timesi.ttf"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_REG_PATH, int(size * SCALE))


def mfont(size, italic=False):
    path = FONT_MATH_ITALIC if italic else FONT_MATH_PATH
    if not Path(path).exists():
        path = FONT_REG_PATH
    return ImageFont.truetype(path, int(size * SCALE))


def s(v):
    return int(round(v * SCALE))


def text_center(draw, cx, cy, text, fnt, fill="#111827"):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((s(cx) - tw / 2 - bbox[0], s(cy) - th / 2 - bbox[1]), text, font=fnt, fill=fill)


def text_left(draw, x, cy, text, fnt, fill="#111827"):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    th = bbox[3] - bbox[1]
    draw.text((s(x) - bbox[0], s(cy) - th / 2 - bbox[1]), text, font=fnt, fill=fill)


def draw_arrow(draw, p1, p2, color="#1F2937", width=2.6, head=11):
    x1, y1, x2, y2 = s(p1[0]), s(p1[1]), s(p2[0]), s(p2[1])
    draw.line([(x1, y1), (x2, y2)], fill=color, width=s(width))
    ang = math.atan2(y2 - y1, x2 - x1)
    hl, hw = s(head), s(head * 0.52)
    pl = (x2 - hl * math.cos(ang) + hw * math.sin(ang), y2 - hl * math.sin(ang) - hw * math.cos(ang))
    pr = (x2 - hl * math.cos(ang) - hw * math.sin(ang), y2 - hl * math.sin(ang) + hw * math.cos(ang))
    draw.polygon([(x2, y2), pl, pr], fill=color)


def draw_block_arrow(draw, cx, y0, y1, shaft_w=12, head_w=26, head_h=16, fill=(248, 180, 180, 210), outline=(220, 80, 80, 255)):
    """Soft translucent downward block arrow (classic SNN paper style)."""
    x0_s, x1_s = cx - shaft_w / 2, cx + shaft_w / 2
    yb = y1 - head_h
    poly = [
        (s(x0_s), s(y0)),
        (s(x1_s), s(y0)),
        (s(x1_s), s(yb)),
        (s(cx + head_w / 2), s(yb)),
        (s(cx), s(y1)),
        (s(cx - head_w / 2), s(yb)),
        (s(x0_s), s(yb)),
    ]
    draw.polygon(poly, fill=fill, outline=outline)
    draw.line(poly + [poly[0]], fill=outline, width=s(1.4))


def load_real_mnist_digit(target_digit=5):
    raw_dir = Path.home() / "snn-ckks-runtime" / "data" / "MNIST" / "raw"
    img_file = raw_dir / "t10k-images-idx3-ubyte"
    lbl_file = raw_dir / "t10k-labels-idx1-ubyte"
    if not img_file.exists() or not lbl_file.exists():
        # fallback clean digit-like image
        im = Image.new("L", (28, 28), 0)
        return im
    with lbl_file.open("rb") as f:
        _, n = struct.unpack(">II", f.read(8))
        labels = f.read(n)
    idx = labels.index(target_digit)
    with img_file.open("rb") as f:
        _, _, rows, cols = struct.unpack(">IIII", f.read(16))
        f.seek(16 + idx * rows * cols)
        buf = f.read(rows * cols)
    return Image.frombytes("L", (cols, rows), buf)


def draw_snn_timestep_column(overlay_draw, base_draw, x_left, cy, step_idx, show_layer_labels=False):
    """
    Draw one time-step unrolled SNN network column:
    Input Current Layer (Conv+BN) -> IF Spiking Layer (V_t) -> Spike Output Layer (S_t)
    using dense dot-arrays and translucent synaptic fan connections.
    """
    # 3 vertical neuron dot columns:
    # Col 0: Direct-encoded current neurons I (Conv1+BN)
    # Col 1: IF membrane potential neurons V_t
    # Col 2: Spike firing neurons S_t
    cols_spec = [
        {"x": x_left, "n": 24, "h": 240, "r": 3.2, "color": (220, 68, 68, 255)},
        {"x": x_left + 115, "n": 18, "h": 180, "r": 3.5, "color": (220, 68, 68, 255)},
        {"x": x_left + 215, "n": 12, "h": 120, "r": 3.8, "color": (185, 28, 28, 255)},
    ]

    col_pts = []
    for spec in cols_spec:
        pts = []
        y0 = cy - spec["h"] / 2
        for i in range(spec["n"]):
            y = y0 + spec["h"] * i / (spec["n"] - 1)
            pts.append((spec["x"], y))
        col_pts.append(pts)

    # Draw delicate translucent synaptic connections on RGBA overlay
    for c_idx in range(len(col_pts) - 1):
        src_pts = col_pts[c_idx]
        dst_pts = col_pts[c_idx + 1]
        for x1, y1 in src_pts:
            for x2, y2 in dst_pts:
                overlay_draw.line([(s(x1), s(y1)), (s(x2), s(y2))], fill=(239, 98, 98, 28), width=s(1.0))

    # Draw neuron dots on top
    for spec, pts in zip(cols_spec, col_pts):
        r = s(spec["r"])
        for x, y in pts:
            base_draw.ellipse([s(x) - r, s(y) - r, s(x) + r, s(y) + r], fill=spec["color"])

    # Membrane state label V_t above middle/right column
    text_center(base_draw, x_left + 178, cy - 118, f"V{step_idx}", mfont(26, italic=True), fill="#111827")
    if step_idx == 1:
        text_center(base_draw, x_left + 178, cy - 90, "V1 = I", font(13, True), fill="#6B7280")
    else:
        text_center(base_draw, x_left + 178, cy - 90, "V2 = V1 - S1 + I", font(13, True), fill="#B91C1C")

    # Layer annotations on the first column only (matching reference style)
    if show_layer_labels:
        text_center(base_draw, x_left, cy + 144, "直接编码层", font(14, True), fill="#1F2937")
        text_center(base_draw, x_left, cy + 165, "(Conv1+BN 融合)", font(12), fill="#6B7280")
        text_center(base_draw, x_left + 115, cy + 114, "IF 脉冲层", font(14, True), fill="#1F2937")
        text_center(base_draw, x_left + 115, cy + 135, "(v+α)²+β", font(12.5, True), fill="#B91C1C")
        text_center(base_draw, x_left + 215, cy + 84, "脉冲特征", font(13.5, True), fill="#1F2937")

    return {
        "x_left": x_left,
        "x_right": x_left + 215,
        "cx": x_left + 108,
        "y_top": cy - 125,
        "y_bot": cy + 125,
    }


def draw_spike_bar(draw, cx, cy, w, h, fill="#F87171", outline="#B91C1C", label=""):
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    draw.rectangle([s(x0), s(y0), s(x1), s(y1)], fill=fill, outline=outline, width=s(1.6))
    # Subtle vertical spike ticks inside the bar to evoke spike vector
    n_ticks = 18
    for i in range(1, n_ticks):
        if (i * 7 + int(cx)) % 3 == 0:
            tx = x0 + w * i / n_ticks
            draw.line([(s(tx), s(y0 + 1)), (s(tx), s(y1 - 1))], fill="#991B1B", width=s(1.6))
    if label:
        text_center(draw, cx, y0 - 18, label, mfont(22, italic=True), fill="#111827")


def build_diagram(out_png: Path):
    base = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    overlay = Image.new("RGBA", (W, H), (255, 255, 255, 0))
    bdraw = ImageDraw.Draw(base)
    odraw = ImageDraw.Draw(overlay)

    # =========================================================================
    # 1. Top: Real MNIST Input Image + Encryption / Direct Coding Context
    # =========================================================================
    mnist_img = load_real_mnist_digit(5).resize((s(132), s(132)), Image.Resampling.NEAREST).convert("RGBA")
    img_cx, img_cy = 560, 118
    img_x0, img_y0 = s(img_cx - 66), s(img_cy - 66)
    base.paste(mnist_img, (img_x0, img_y0))
    bdraw.rectangle([img_x0, img_y0, img_x0 + s(132), img_y0 + s(132)], outline="#111827", width=s(2.2))

    text_left(bdraw, img_cx + 84, img_cy - 26, "输入图像 X（密文 ct_in）", font(16, True), fill="#111827")
    text_left(bdraw, img_cx + 84, img_cy + 2, "1×28×28 (MNIST) / 3×32×32 (CIFAR-10)", font(13), fill="#4B5563")
    text_left(bdraw, img_cx + 84, img_cy + 26, "4 图 SIMD 交错打包 | N = 8192 (4096 槽)", font(13, True), fill="#1D4ED8")

    # =========================================================================
    # 2. Fan-out arrows from Input Image to Time Steps t = 1 and t = 2
    # =========================================================================
    cy_mid = 455
    col1_x = 185
    col2_x = 715

    # Arrows from input image down to t=1 and t=2
    draw_arrow(bdraw, (img_cx - 42, img_cy + 74), (col1_x + 95, cy_mid - 142), color="#1F2937", width=3.0, head=13)
    draw_arrow(bdraw, (img_cx + 42, img_cy + 74), (col2_x + 95, cy_mid - 142), color="#1F2937", width=3.0, head=13)

    # Time-step labels along arrows (warm coral red, matching reference aesthetic)
    text_center(bdraw, 325, 240, "t = 1", mfont(26, italic=True), fill="#E15B5B")
    text_center(bdraw, 815, 240, "t = 2 (T = 2)", mfont(24, italic=True), fill="#E15B5B")

    # Shared-weight annotation between the two fan-out arrows
    text_center(bdraw, img_cx, 250, "共享 Conv1+BN 权重", font(14, True), fill="#374151")
    text_center(bdraw, img_cx, 272, "恒定突触电流 I 注入", font(13), fill="#6B7280")

    # =========================================================================
    # 3. Unrolled SNN Columns (t=1 and t=2) + Horizontal Membrane State Transfer
    # =========================================================================
    c1 = draw_snn_timestep_column(odraw, bdraw, col1_x, cy_mid, step_idx=1, show_layer_labels=True)
    c2 = draw_snn_timestep_column(odraw, bdraw, col2_x, cy_mid, step_idx=2, show_layer_labels=False)

    # Composite translucent synaptic lines onto base
    base = Image.alpha_composite(base, overlay)
    bdraw = ImageDraw.Draw(base)

    # Redraw crisp dots/labels on top of composite? Dots were already on base before composite,
    # and alpha=28 lines on top barely affect them, looks very smooth!
    # Now draw horizontal membrane potential transfer arrow between t=1 and t=2:
    trans_y = cy_mid
    draw_arrow(bdraw, (c1["x_right"] + 28, trans_y), (c2["x_left"] - 28, trans_y), color="#B91C1C", width=3.2, head=13)
    text_center(bdraw, (c1["x_right"] + c2["x_left"]) / 2, trans_y - 34, "跨时间步膜电位传递", font(14.5, True), fill="#B91C1C")
    text_center(bdraw, (c1["x_right"] + c2["x_left"]) / 2, trans_y - 12, "无泄漏软重置 (leak = 1.0)", font(12.5), fill="#4B5563")
    text_center(bdraw, (c1["x_right"] + c2["x_left"]) / 2, trans_y + 22, "V2 = V1 - S1 + I  (0 Level)", font(13, True), fill="#111827")

    # =========================================================================
    # 4. Downward Block Arrows -> Per-Step Spike Outputs S1, S2
    # =========================================================================
    spike_y = 755
    draw_block_arrow(bdraw, c1["cx"], cy_mid + 184, spike_y - 44)
    draw_block_arrow(bdraw, c2["cx"], cy_mid + 148, spike_y - 44)

    draw_spike_bar(bdraw, c1["cx"], spike_y, 210, 16, fill="#FCA5A5", outline="#B91C1C", label="S1")
    draw_spike_bar(bdraw, c2["cx"], spike_y, 210, 16, fill="#FCA5A5", outline="#B91C1C", label="S2")

    text_center(bdraw, c1["cx"], spike_y + 24, "t = 1 脉冲输出 (8×14×14 / 16×16×16)", font(12.5), fill="#4B5563")
    text_center(bdraw, c2["cx"], spike_y + 24, "t = 2 脉冲输出 (8×14×14 / 16×16×16)", font(12.5), fill="#4B5563")

    # =========================================================================
    # 5. Temporal Aggregation -> Rate Decoding -> Linear Readout -> Argmax
    # =========================================================================
    sum_cx, sum_y = 560, 910
    draw_arrow(bdraw, (c1["cx"] + 20, spike_y + 42), (sum_cx - 48, sum_y - 24), color="#1F2937", width=2.8, head=12)
    draw_arrow(bdraw, (c2["cx"] - 20, spike_y + 42), (sum_cx + 48, sum_y - 24), color="#1F2937", width=2.8, head=12)

    draw_spike_bar(bdraw, sum_cx, sum_y, 230, 18, fill="#DC2626", outline="#7F1D1D")
    text_center(bdraw, sum_cx, sum_y + 30, "脉冲发放率汇聚：A = (1/T) ∑ St  (T = 2)", font(15, True), fill="#111827")

    # Down arrow to FC Readout & Prediction
    draw_arrow(bdraw, (sum_cx, sum_y + 48), (sum_cx, sum_y + 92), color="#1F2937", width=2.8, head=12)
    bdraw.rounded_rectangle(
        [s(sum_cx - 240), s(sum_y + 98), s(sum_cx + 240), s(sum_y + 152)],
        radius=s(10),
        fill="#EFF6FF",
        outline="#2563EB",
        width=s(2.0),
    )
    text_center(
        bdraw,
        sum_cx,
        sum_y + 125,
        "全连接读出层 FC (10 类)  →  解密 & Argmax 分类",
        font(15, True),
        fill="#1E3A8A",
    )

    # =========================================================================
    # 6. Right Side Minimalist CKKS Depth Ladder (Level 0 -> Level 4, N=8192)
    # =========================================================================
    rx = 1095
    # Vertical subtle divider line
    bdraw.line([(s(rx - 45), s(75)), (s(rx - 45), s(1055))], fill="#E5E7EB", width=s(2))

    text_center(bdraw, rx + 120, 88, "CKKS 密文深度对应", font(16, True), fill="#1E3A5F")
    text_center(bdraw, rx + 120, 114, "(N = 8192, 36/30 bit, BV)", font(13, True), fill="#2563EB")

    levels = [
        (195, "Level 0", "输入密文 ct_in", "#EFF6FF", "#2563EB"),
        (345, "Level 1", "Conv1 + BN 融合\n(Hoisting 卷积)", "#F0FDFA", "#0D9488"),
        (505, "Level 2", "t = 1 IF 发放 S1\nEvalSquare(V1+α)+β", "#FEF2F2", "#DC2626"),
        (665, "Level 3", "软重置 (0 Level) +\nt = 2 IF 发放 S2", "#FEF2F2", "#B91C1C"),
        (825, "Level 3", "脉冲率汇聚 ∑St\n(纯加法，0 Level)", "#FFFBEB", "#D97706"),
        (985, "Level 4", "FC 读出 + 树形旋转\n→ 10 类密文解密", "#EEF2FF", "#4338CA"),
    ]

    for idx, (ly, lv_tag, desc, bg, bd) in enumerate(levels):
        bx0, by0, bx1, by1 = rx - 10, ly - 38, rx + 250, ly + 38
        bdraw.rounded_rectangle([s(bx0), s(by0), s(bx1), s(by1)], radius=s(10), fill=bg, outline=bd, width=s(1.8))
        # Left level badge
        bdraw.rounded_rectangle([s(bx0 + 8), s(ly - 14), s(bx0 + 82), s(ly + 14)], radius=s(6), fill=bd)
        text_center(bdraw, bx0 + 45, ly, lv_tag, font(12.5, True), fill="#FFFFFF")
        lines = desc.split("\n")
        if len(lines) == 1:
            text_left(bdraw, bx0 + 92, ly, lines[0], font(12.5, True), fill="#111827")
        else:
            text_left(bdraw, bx0 + 92, ly - 11, lines[0], font(12.5, True), fill="#111827")
            text_left(bdraw, bx0 + 92, ly + 11, lines[1], font(11.5), fill="#4B5563")
        if idx < len(levels) - 1:
            draw_arrow(bdraw, (rx + 120, by1 + 4), (rx + 120, levels[idx + 1][0] - 42), color="#64748B", width=2.0, head=8)

    # Save crisp 300 DPI PNG
    final_img = base.convert("RGB").resize((W // 2, H // 2), Image.Resampling.LANCZOS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_png, dpi=(300, 300))
    print(f"Saved {out_png} ({final_img.size[0]}x{final_img.size[1]})")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    build_diagram(project_root / "docs" / "figures" / "snn_network_architecture.png")

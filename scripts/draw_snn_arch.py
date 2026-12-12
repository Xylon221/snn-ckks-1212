from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

SCALE = 2
W, H = 1800 * SCALE, 820 * SCALE

FONT_REG_PATH = "/mnt/c/Windows/Fonts/msyh.ttc"
FONT_BOLD_PATH = "/mnt/c/Windows/Fonts/msyhbd.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_REG_PATH, int(size * SCALE))


def s(v):
    return int(round(v * SCALE))


def text_center(draw, cx, cy, text, fnt, fill="#0F172A"):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((s(cx) - tw / 2 - bbox[0], s(cy) - th / 2 - bbox[1]), text, font=fnt, fill=fill)


def text_left(draw, x, cy, text, fnt, fill="#0F172A"):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    th = bbox[3] - bbox[1]
    draw.text((s(x) - bbox[0], s(cy) - th / 2 - bbox[1]), text, font=fnt, fill=fill)


def multiline_center(draw, cx, cy, lines, fonts, fill="#0F172A", line_gap=5):
    if not isinstance(fonts, list):
        fonts = [fonts] * len(lines)
    if not isinstance(fill, list):
        fills = [fill] * len(lines)
    else:
        fills = fill
    metrics = []
    total_h = 0
    for txt, fnt in zip(lines, fonts):
        bbox = draw.textbbox((0, 0), txt, font=fnt)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        metrics.append((bbox, w, h))
        total_h += h
    total_h += s(line_gap) * (len(lines) - 1)
    y = s(cy) - total_h / 2
    for (txt, fnt, col), (bbox, w, h) in zip(zip(lines, fonts, fills), metrics):
        draw.text((s(cx) - w / 2 - bbox[0], y - bbox[1]), txt, font=fnt, fill=col)
        y += h + s(line_gap)


def pill(draw, cx, cy, w, h, text, fill, text_fill="#FFFFFF", fnt=None):
    x0, y0, x1, y1 = [s(v) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]
    draw.rounded_rectangle([x0, y0, x1, y1], radius=s(h / 2), fill=fill, outline=fill)
    text_center(draw, cx, cy, text, fnt or font(14, True), fill=text_fill)


def draw_dashed_line(draw, p1, p2, color="#64748B", width=1.6, dash=6, gap=4):
    x1, y1 = s(p1[0]), s(p1[1])
    x2, y2 = s(p2[0]), s(p2[1])
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist == 0:
        return
    dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
    d, g, w = s(dash), s(gap), s(width)
    cur = 0
    while cur < dist:
        nxt = min(cur + d, dist)
        draw.line([(x1 + dx * cur, y1 + dy * cur), (x1 + dx * nxt, y1 + dy * nxt)], fill=color, width=w)
        cur += d + g


def draw_arrow(draw, p1, p2, color="#334155", width=2.4, head=10):
    x1, y1, x2, y2 = s(p1[0]), s(p1[1]), s(p2[0]), s(p2[1])
    draw.line([(x1, y1), (x2, y2)], fill=color, width=s(width))
    ang = math.atan2(y2 - y1, x2 - x1)
    hl, hw = s(head), s(head * 0.55)
    pl = (x2 - hl * math.cos(ang) + hw * math.sin(ang), y2 - hl * math.sin(ang) - hw * math.cos(ang))
    pr = (x2 - hl * math.cos(ang) - hw * math.sin(ang), y2 - hl * math.sin(ang) + hw * math.cos(ang))
    draw.polygon([(x2, y2), pl, pr], fill=color)


def draw_tensor_3d(
    draw,
    cx,
    cy,
    face_w,
    face_h,
    depth_x,
    depth_y,
    front_fill,
    top_fill,
    side_fill,
    outline="#1E293B",
    slices=0,
    grid=0,
    spike_cells=None,
):
    x0 = cx - face_w / 2
    y0 = cy - face_h / 2
    x1 = cx + face_w / 2
    y1 = cy + face_h / 2
    dx, dy = depth_x, -depth_y

    top_poly = [(s(x0), s(y0)), (s(x0 + dx), s(y0 + dy)), (s(x1 + dx), s(y0 + dy)), (s(x1), s(y0))]
    side_poly = [(s(x1), s(y0)), (s(x1 + dx), s(y0 + dy)), (s(x1 + dx), s(y1 + dy)), (s(x1), s(y1))]
    front_poly = [(s(x0), s(y0)), (s(x1), s(y0)), (s(x1), s(y1)), (s(x0), s(y1))]

    draw.polygon(top_poly, fill=top_fill, outline=outline)
    draw.polygon(side_poly, fill=side_fill, outline=outline)
    draw.polygon(front_poly, fill=front_fill, outline=outline)

    # Optional highlighted spike cells on the front face
    if spike_cells and grid > 1:
        cw = face_w / grid
        ch = face_h / grid
        for r, c in spike_cells:
            rx0 = x0 + c * cw + 1
            ry0 = y0 + r * ch + 1
            draw.rectangle([s(rx0), s(ry0), s(rx0 + cw - 2), s(ry0 + ch - 2)], fill="#EA580C")

    lw = s(1.8)
    for poly in (top_poly, side_poly, front_poly):
        draw.line(poly + [poly[0]], fill=outline, width=lw)

    if slices > 1:
        for i in range(1, slices):
            t = i / slices
            sx0, sy0 = x0 + dx * t, y0 + dy * t
            sx1, sy1 = x1 + dx * t, y0 + dy * t
            sy2 = y1 + dy * t
            draw.line([(s(sx0), s(sy0)), (s(sx1), s(sy1))], fill=outline, width=s(0.9))
            draw.line([(s(sx1), s(sy1)), (s(sx1), s(sy2))], fill=outline, width=s(0.9))

    if grid > 1:
        for i in range(1, grid):
            gx = x0 + face_w * i / grid
            gy = y0 + face_h * i / grid
            draw.line([(s(gx), s(y0)), (s(gx), s(y1))], fill="#CBD5E1", width=s(0.8))
            draw.line([(s(x0), s(gy)), (s(x1), s(gy))], fill="#CBD5E1", width=s(0.8))

    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "right_x": x1 + dx,
        "top_y": y0 + dy,
        "cx": cx,
        "cy": cy,
    }


def draw_conv_projection(draw, src_box, dst_box, win_size=26, color="#DC2626"):
    wx0 = src_box["cx"] - win_size * 0.2
    wy0 = src_box["cy"] - win_size * 0.7
    wx1 = wx0 + win_size
    wy1 = wy0 + win_size
    draw.rectangle([s(wx0), s(wy0), s(wx1), s(wy1)], fill="#FEE2E2", outline=color, width=s(1.8))

    tx = dst_box["x0"] + (dst_box["x1"] - dst_box["x0"]) * 0.32
    ty = dst_box["cy"] - (dst_box["y1"] - dst_box["y0"]) * 0.15
    draw.rectangle([s(tx - 4), s(ty - 4), s(tx + 4), s(ty + 4)], fill=color, outline=color)

    draw_dashed_line(draw, (wx1, wy0), (tx, ty), color=color, width=1.4, dash=5, gap=4)
    draw_dashed_line(draw, (wx1, wy1), (tx, ty), color=color, width=1.4, dash=5, gap=4)


def draw_fc_vector(draw, cx, cy, w, h, cells, fill="#E0E7FF", outline="#4338CA", highlight_idx=None):
    x0, y0 = cx - w / 2, cy - h / 2
    cell_h = h / cells
    for i in range(cells):
        cy0 = y0 + i * cell_h
        cy1 = cy0 + cell_h
        cfill = "#4F46E5" if (highlight_idx is not None and i == highlight_idx) else fill
        draw.rectangle([s(x0), s(cy0), s(x0 + w), s(cy1)], fill=cfill, outline=outline, width=s(1.4))
    return {"x0": x0, "y0": y0, "x1": x0 + w, "y1": y0 + h, "cx": cx, "cy": cy}


def draw_membrane_waveform(draw, box):
    """Draw IF neuron membrane potential charging & soft-reset sawtooth waveform."""
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([s(x0), s(y0), s(x1), s(y1)], radius=s(10), fill="#FFFFFF", outline="#D97706", width=s(1.6))
    text_center(draw, (x0 + x1) / 2, y0 + 18, "IF 神经元膜电位充放电波形 v(t)", font(13, True), fill="#92400E")

    # Axes
    ax_x0, ax_x1 = x0 + 38, x1 - 22
    ax_y1, ax_y0 = y1 - 46, y0 + 40
    draw_arrow(draw, (ax_x0, ax_y1), (ax_x1, ax_y1), color="#475569", width=1.6, head=7)
    draw_arrow(draw, (ax_x0, ax_y1), (ax_x0, ax_y0 - 4), color="#475569", width=1.6, head=7)
    text_center(draw, ax_x0 - 16, ax_y0 + 2, "v(t)", font(11.5, True), fill="#475569")
    text_center(draw, ax_x1 - 6, ax_y1 + 14, "t", font(11.5, True), fill="#475569")

    # Threshold line Vth
    vth_y = ax_y0 + 24
    draw_dashed_line(draw, (ax_x0, vth_y), (ax_x1 - 12, vth_y), color="#DC2626", width=1.5, dash=5, gap=4)
    text_left(draw, ax_x0 + 4, vth_y - 11, "阈值 Vth = 1.0", font(10.5, True), fill="#DC2626")

    # Charging & Soft-reset waveform (T=2 steps)
    span_x = ax_x1 - ax_x0 - 20
    t0_x = ax_x0 + span_x * 0.42
    t1_x = ax_x0 + span_x * 0.86
    reset_y = ax_y1 - 24
    peak0_y = vth_y - 8
    peak1_y = vth_y - 12

    pts = [
        (ax_x0, ax_y1),
        (t0_x, peak0_y),      # charge to fire at t=0
        (t0_x + 4, reset_y),  # soft reset: v - s0
        (t1_x, peak1_y),      # charge again to fire at t=1
        (t1_x + 4, reset_y + 6),  # soft reset: v - s1
    ]
    for i in range(len(pts) - 1):
        col = "#DC2626" if (i in (1, 3)) else "#2563EB"
        draw.line([(s(pts[i][0]), s(pts[i][1])), (s(pts[i + 1][0]), s(pts[i + 1][1]))], fill=col, width=s(2.4))

    # Peak fire dots
    for px, py in ((t0_x, peak0_y), (t1_x, peak1_y)):
        r = s(4)
        draw.ellipse([s(px) - r, s(py) - r, s(px) + r, s(py) + r], fill="#DC2626", outline="#FFFFFF", width=s(1))

    # Labels
    text_center(draw, t0_x, ax_y1 + 12, "t=0", font(11, True), fill="#0F172A")
    text_center(draw, t1_x, ax_y1 + 12, "t=1", font(11, True), fill="#0F172A")
    text_left(draw, t0_x + 12, reset_y + 8, "软重置 (-s0)", font(10.5, True), fill="#DC2626")
    text_center(draw, (x0 + x1) / 2, y1 - 12, "CKKS 近似发放：s(v) = (v + αc)² + βc", font(11, True), fill="#1E3A5F")


def draw_spike_train(draw, box):
    """Draw SNN vertical spike train impulses & rate decoding."""
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([s(x0), s(y0), s(x1), s(y1)], radius=s(10), fill="#FFFFFF", outline="#D97706", width=s(1.6))
    text_center(draw, (x0 + x1) / 2, y0 + 18, "脉冲序列输出 s[t] 与发放率解码", font(13, True), fill="#92400E")

    # 3 neuron channel rows with vertical spike bars
    row_labels = ["通道 c1", "通道 c2", "通道 c3"]
    # (relative_x, height_ratio, is_strong)
    spikes_per_row = [
        [(0.22, 0.85, True), (0.34, 0.35, False), (0.68, 0.95, True), (0.80, 0.40, False)],
        [(0.22, 0.30, False), (0.68, 0.90, True)],
        [(0.22, 0.92, True), (0.50, 0.45, False), (0.68, 0.82, True)],
    ]
    tx0, tx1 = x0 + 68, x1 - 24
    top_y = y0 + 48
    row_gap = 34

    # Vertical dashed markers for t=0 and t=1
    t0_mx = tx0 + (tx1 - tx0) * 0.22
    t1_mx = tx0 + (tx1 - tx0) * 0.68
    draw_dashed_line(draw, (t0_mx, top_y - 8), (t0_mx, top_y + row_gap * 2 + 12), color="#F59E0B", width=1.1, dash=3, gap=3)
    draw_dashed_line(draw, (t1_mx, top_y - 8), (t1_mx, top_y + row_gap * 2 + 12), color="#F59E0B", width=1.1, dash=3, gap=3)

    for idx, (label, spikes) in enumerate(zip(row_labels, spikes_per_row)):
        ry = top_y + idx * row_gap + 14
        text_left(draw, x0 + 14, ry - 4, label, font(11, True), fill="#475569")
        draw.line([(s(tx0), s(ry)), (s(tx1), s(ry))], fill="#94A3B8", width=s(1.4))
        for rx, hr, strong in spikes:
            sx = tx0 + (tx1 - tx0) * rx
            sh = 24 * hr
            col = "#EA580C" if strong else "#F59E0B"
            lw = s(3.0 if strong else 2.0)
            draw.line([(s(sx), s(ry)), (s(sx), s(ry - sh))], fill=col, width=lw)
            r = s(3.2 if strong else 2.2)
            draw.ellipse([s(sx) - r, s(ry - sh) - r, s(sx) + r, s(ry - sh) + r], fill=col)

    text_center(draw, t0_mx, top_y + row_gap * 2 + 24, "t=0 (s0)", font(11, True), fill="#B45309")
    text_center(draw, t1_mx, top_y + row_gap * 2 + 24, "t=1 (s1)", font(11, True), fill="#B45309")
    text_center(draw, (x0 + x1) / 2, y1 - 11, "速率解码：A = (s0 + s1) / 2 （1/2 吸收至 FC 权重）", font(11, True), fill="#1E3A5F")


def build_n8192_snn_diagram(out_png: Path):
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Outer academic panel
    draw.rounded_rectangle([s(26), s(22), s(1774), s(798)], radius=s(16), fill="#FAFBFD", outline="#CBD5E1", width=s(2))
    pill(
        draw,
        300,
        52,
        510,
        34,
        "UltraLight-N8192 低深度 IF-SNN 网络模型结构",
        fill="#1E3A5F",
        fnt=font(16.5, True),
    )
    text_center(
        draw,
        1335,
        52,
        "CKKS 参数：N = 8192, slots = 4096, depth = 4, 36/30 bit, BV KeySwitch (128-bit 安全)",
        font(13.5, True),
        fill="#475569",
    )

    cy = 270

    # 1. Input Image Tensor X
    in_box = draw_tensor_3d(
        draw, 132, cy, 128, 128, 18, 13, "#DBEAFE", "#EFF6FF", "#93C5FD", "#1D4ED8", slices=3, grid=6
    )
    multiline_center(
        draw,
        140,
        408,
        ["输入图像 X", "1×28×28 (MNIST / FMNIST)", "3×32×32 (CIFAR-10)", "像素归一化 [0, 1]"],
        [font(15, True), font(12.5), font(12.5), font(12)],
        ["#1E3A5F", "#334155", "#334155", "#64748B"],
    )

    # 2. Conv1 + BN -> Synaptic Current Tensor I
    c1_box = draw_tensor_3d(
        draw, 412, cy, 94, 94, 42, 28, "#CCFBF1", "#F0FDFA", "#5EEAD4", "#0F766E", slices=6, grid=4
    )
    draw_conv_projection(draw, in_box, c1_box, win_size=26, color="#DC2626")
    multiline_center(
        draw,
        282,
        148,
        ["Conv1 (3×3, s=2, p=1)", "+ BN 等价融合 (0 额外深度)", "直接编码 (Direct Coding)", "[Level 0 → 1]"],
        [font(14, True), font(12.5), font(12), font(12.5, True)],
        ["#0F766E", "#475569", "#64748B", "#0F766E"],
    )
    multiline_center(
        draw,
        430,
        408,
        ["突触输入电流 I", "8×14×14 (MNIST / FMNIST)", "16×16×16 (CIFAR-10)", "恒定电流注入 IF 层"],
        [font(15, True), font(12.5), font(12.5), font(12)],
        ["#0F766E", "#334155", "#334155", "#64748B"],
    )

    # 3. Core SNN Block (Large focal box with 3D spike maps + waveform + spike train)
    draw.rounded_rectangle([s(545), s(94), s(1225), s(696)], radius=s(14), fill="#FFFBEB", outline="#D97706", width=s(2.4))
    pill(
        draw,
        885,
        120,
        540,
        28,
        "2 步无泄漏 IF 脉冲神经元层（T = 2, leak = 1.0）",
        fill="#D97706",
        fnt=font(14.5, True),
    )

    # 3a. Top half of SNN box: 3D Spike Feature Maps s0 -> Soft Reset -> s1
    s0_box = draw_tensor_3d(
        draw,
        690,
        255,
        82,
        82,
        38,
        25,
        "#FEF3C7",
        "#FFFBEB",
        "#FCD34D",
        "#B45309",
        slices=5,
        grid=4,
        spike_cells=[(0, 1), (1, 2), (2, 0), (2, 2), (3, 1), (3, 3)],
    )
    multiline_center(
        draw,
        705,
        354,
        ["t = 0 脉冲特征图 s0", "s0 = (I + αc)² + βc", "[Level 1 → 2]"],
        [font(13.5, True), font(12.5), font(12, True)],
        ["#92400E", "#0F172A", "#D97706"],
    )

    # Soft reset feedback arrow between s0 and s1
    draw_arrow(draw, (780, 255), (955, 255), color="#DC2626", width=2.5, head=10)
    multiline_center(
        draw,
        867,
        214,
        ["膜电位软重置反馈", "v1 = v0 - s0 + I", "(纯加减，0 Level)"],
        [font(12.5, True), font(13, True), font(11.5)],
        ["#DC2626", "#0F172A", "#92400E"],
    )

    s1_box = draw_tensor_3d(
        draw,
        1040,
        255,
        82,
        82,
        38,
        25,
        "#FDE68A",
        "#FEF9C3",
        "#F59E0B",
        "#B45309",
        slices=5,
        grid=4,
        spike_cells=[(0, 2), (1, 0), (1, 3), (2, 1), (2, 3), (3, 0), (3, 2)],
    )
    multiline_center(
        draw,
        1055,
        354,
        ["t = 1 脉冲特征图 s1", "s1 = (v1 + αc)² + βc", "[Level 2 → 3]"],
        [font(13.5, True), font(12.5), font(12, True)],
        ["#92400E", "#0F172A", "#D97706"],
    )

    # Subtle separator dashed line between 3D spike tensors and SNN dynamics waveforms
    draw_dashed_line(draw, (570, 412), (1200, 412), color="#F59E0B", width=1.4, dash=6, gap=4)

    # 3b. Bottom half of SNN box: Membrane potential waveform (left) + Spike train (right)
    draw_membrane_waveform(draw, (570, 430, 875, 675))
    draw_spike_train(draw, (898, 430, 1200, 675))

    # Arrow from Conv1 current I into SNN box
    draw_arrow(draw, (505, cy), (543, cy), color="#1E293B", width=2.6)

    # 4. Rate-Decoded Spike Feature Tensor A
    act_box = draw_tensor_3d(
        draw, 1335, cy, 86, 86, 40, 26, "#E0E7FF", "#EEF2FF", "#A5B4FC", "#4338CA", slices=6, grid=4
    )
    draw_arrow(draw, (1225, cy), (1288, cy), color="#1E293B", width=2.6)
    multiline_center(
        draw,
        1352,
        408,
        ["平均发放率特征图 A", "A = (s0 + s1) / 2", "8×14×14 / 16×16×16", "（无池化，保空间信息）"],
        [font(14.5, True), font(12.5, True), font(12.5), font(11.5)],
        ["#4338CA", "#1E3A5F", "#334155", "#64748B"],
    )

    # 5. Flatten + FC -> 1x10 Classification Output
    fc_in = draw_fc_vector(draw, 1525, cy, 24, 190, 10, fill="#E0E7FF", outline="#4338CA")
    fc_out = draw_fc_vector(draw, 1690, cy, 28, 154, 10, fill="#DCFCE7", outline="#15803D", highlight_idx=2)

    draw_arrow(draw, (1428, cy), (1508, cy), color="#4338CA", width=2.3)
    text_center(draw, 1468, cy - 18, "Flatten", font(12.5, True), fill="#4338CA")

    for iy in (fc_in["y0"] + 12, cy - 38, cy + 38, fc_in["y1"] - 12):
        for oy in (fc_out["y0"] + 10, cy, fc_out["y1"] - 10):
            draw.line([(s(fc_in["x1"]), s(iy)), (s(fc_out["x0"]), s(oy))], fill="#94A3B8", width=s(1.0))

    multiline_center(
        draw,
        1608,
        148,
        ["全连接读出 (FC)", "1568 / 4096 → 10", "已吸收 1/T 系数", "[Level 3 → 4]"],
        [font(14, True), font(12.5), font(12), font(12.5, True)],
        ["#4338CA", "#475569", "#64748B", "#4338CA"],
    )
    multiline_center(
        draw,
        1690,
        408,
        ["10 类 Logit", "Argmax 预测", "明密文一致 100%"],
        [font(14.5, True), font(12.5), font(12.5, True)],
        ["#15803D", "#334155", "#15803D"],
    )

    # Left & Right side legend/summary cards below non-SNN regions so layout feels balanced
    draw.rounded_rectangle([s(52), s(495), s(505), s(696)], radius=s(12), fill="#F8FAFC", outline="#CBD5E1", width=s(1.5))
    multiline_center(
        draw,
        278,
        595,
        [
            "SNN 相对传统 CNN 的核心特征",
            "• 时间维展开：单一卷积电流 I 在 T=2 步重复注入",
            "• 内部状态演化：维护膜电位 v(t) 与软重置反馈",
            "• 权重跨步共享：不增加卷积参数量，增强非线性",
            "• 密文友好近似：以 1 Level 二次发放替代阶跃",
        ],
        [font(14, True), font(12.5), font(12.5), font(12.5), font(12.5)],
        ["#1E3A5F", "#334155", "#334155", "#334155", "#0F766E"],
        line_gap=10,
    )

    draw.rounded_rectangle([s(1265), s(495), s(1748), s(696)], radius=s(12), fill="#F0FDF4", outline="#86EFAC", width=s(1.5))
    multiline_center(
        draw,
        1506,
        595,
        [
            "UltraLight-N8192 实测性能（CPU 8 核）",
            "• MNIST：97.23%  |  41.3 ms/图 (140 ms/批)",
            "• Fashion-MNIST：87.24%  |  43.7 ms/图 (150 ms/批)",
            "• CIFAR-10：61.24%  |  106.1 ms/图 (397 ms/批)",
            "• 总深度仅 4 级，峰值内存 398~585 MiB",
        ],
        [font(14, True), font(12.5, True), font(12.5, True), font(12.5, True), font(12.5)],
        ["#15803D", "#0F172A", "#0F172A", "#0F172A", "#475569"],
        line_gap=10,
    )

    # Bottom bar
    draw.rounded_rectangle([s(52), s(724), s(1748), s(770)], radius=s(10), fill="#0F172A", outline="#0F172A")
    text_center(
        draw,
        900,
        747,
        "乘法深度分解：Conv1 (1 Level) + IF t=0 (1 Level) + 软重置 (0 Level) + IF t=1 (1 Level) + FC Readout (1 Level) = 4 Levels  →  128-bit 安全下仅需 N = 8192",
        font(13.5, True),
        fill="#FFFFFF",
    )

    final_img = img.resize((W // 2, H // 2), Image.Resampling.LANCZOS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_png, dpi=(300, 300))
    print(f"Saved {out_png} ({final_img.size[0]}x{final_img.size[1]})")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    build_n8192_snn_diagram(project_root / "docs" / "figures" / "snn_network_architecture.png")

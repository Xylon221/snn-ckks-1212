from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

SCALE = 2
W, H = 1800 * SCALE, 1060 * SCALE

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
):
    """Draw a 3D isometric-like cuboid representing a feature map tensor (C x H x W)."""
    # Front face centered at (cx, cy)
    x0 = cx - face_w / 2
    y0 = cy - face_h / 2
    x1 = cx + face_w / 2
    y1 = cy + face_h / 2

    # Offset for 3D depth (going up-right)
    dx, dy = depth_x, -depth_y

    # Top face polygon
    top_poly = [(s(x0), s(y0)), (s(x0 + dx), s(y0 + dy)), (s(x1 + dx), s(y0 + dy)), (s(x1), s(y0))]
    # Right side face polygon
    side_poly = [(s(x1), s(y0)), (s(x1 + dx), s(y0 + dy)), (s(x1 + dx), s(y1 + dy)), (s(x1), s(y1))]
    # Front face rect
    front_poly = [(s(x0), s(y0)), (s(x1), s(y0)), (s(x1), s(y1)), (s(x0), s(y1))]

    draw.polygon(top_poly, fill=top_fill, outline=outline)
    draw.polygon(side_poly, fill=side_fill, outline=outline)
    draw.polygon(front_poly, fill=front_fill, outline=outline)

    # Outline with crisp width
    lw = s(1.8)
    for poly in (top_poly, side_poly, front_poly):
        draw.line(poly + [poly[0]], fill=outline, width=lw)

    # Channel slice lines along depth
    if slices > 1:
        for i in range(1, slices):
            t = i / slices
            sx0, sy0 = x0 + dx * t, y0 + dy * t
            sx1, sy1 = x1 + dx * t, y0 + dy * t
            sy2 = y1 + dy * t
            draw.line([(s(sx0), s(sy0)), (s(sx1), s(sy1))], fill=outline, width=s(0.9))
            draw.line([(s(sx1), s(sy1)), (s(sx1), s(sy2))], fill=outline, width=s(0.9))

    # Optional faint spatial grid on front face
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
    """Draw a 3x3 sliding window on src front face projecting to a point on dst front face."""
    # Source 3x3 patch on upper-right area of src front face
    wx0 = src_box["cx"] - win_size * 0.2
    wy0 = src_box["cy"] - win_size * 0.7
    wx1 = wx0 + win_size
    wy1 = wy0 + win_size
    draw.rectangle([s(wx0), s(wy0), s(wx1), s(wy1)], fill="#FEE2E2", outline=color, width=s(1.8))

    # Target point on dst front face
    tx = dst_box["x0"] + (dst_box["x1"] - dst_box["x0"]) * 0.32
    ty = dst_box["cy"] - (dst_box["y1"] - dst_box["y0"]) * 0.15
    draw.rectangle([s(tx - 4), s(ty - 4), s(tx + 4), s(ty + 4)], fill=color, outline=color)

    # Dashed projection rays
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


def draw_panel_box(draw, xy, title_text, subtitle_text):
    x0, y0, x1, y1 = [s(v) for v in xy]
    draw.rounded_rectangle([x0, y0, x1, y1], radius=s(16), fill="#FAFBFD", outline="#CBD5E1", width=s(2))
    pill(draw, xy[0] + 255, xy[1] + 28, 470, 32, title_text, fill="#1E3A5F", fnt=font(15.5, True))
    text_center(draw, xy[2] - 320, xy[1] + 28, subtitle_text, font(13, True), fill="#475569")


def build_architecture_diagram(out_png: Path):
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # =========================================================================
    # PANEL (a): UltraLight-N8192 (1-Conv + 2-Step IF + FC, depth=4)
    # =========================================================================
    draw_panel_box(
        draw,
        (30, 24, 1770, 508),
        "(a) UltraLight-N8192 网络结构（1-Conv + 2-Step IF + FC）",
        "CKKS: N = 8192, depth = 4, 36/30 bit, BV KeySwitch  |  单批 140 ms (MNIST)",
    )

    cy_a = 275
    # 1. Input Tensor
    in_a = draw_tensor_3d(
        draw, 145, cy_a, 124, 124, 16, 12, "#DBEAFE", "#EFF6FF", "#93C5FD", "#1D4ED8", slices=3, grid=6
    )
    multiline_center(
        draw,
        152,
        405,
        ["输入图像 X", "1×28×28 (MNIST/FMNIST)", "3×32×32 (CIFAR-10)"],
        [font(15, True), font(12.5), font(12.5)],
        ["#1E3A5F", "#334155", "#334155"],
    )

    # 2. Conv1 + BN output current I
    conv1_a = draw_tensor_3d(
        draw, 445, cy_a, 92, 92, 42, 28, "#CCFBF1", "#F0FDFA", "#5EEAD4", "#0F766E", slices=6, grid=4
    )
    draw_conv_projection(draw, in_a, conv1_a, win_size=26, color="#DC2626")
    multiline_center(
        draw,
        302,
        152,
        ["Conv1 (3×3, s=2, p=1)", "+ BN 融合 (0 额外深度)", "[Level 0 → 1]"],
        [font(14, True), font(12.5), font(12.5, True)],
        ["#0F766E", "#475569", "#0F766E"],
    )
    multiline_center(
        draw,
        462,
        405,
        ["输入电流特征图 I", "8×14×14 (MNIST/FMNIST)", "16×16×16 (CIFAR-10)"],
        [font(15, True), font(12.5), font(12.5)],
        ["#0F766E", "#334155", "#334155"],
    )

    # 3. 2-Step IF Spiking Dynamics Box (Expanded with 3D spike maps s0, s1)
    draw.rounded_rectangle([s(585), s(118), s(1140), s(442)], radius=s(14), fill="#FFFBEB", outline="#D97706", width=s(2))
    text_center(draw, 862, 142, "2 步无泄漏 IF 脉冲神经元（T=2, leak=1.0, 每通道配方二次激活）", font(14.5, True), fill="#B45309")

    # s0 spike tensor
    s0_a = draw_tensor_3d(
        draw, 695, 255, 76, 76, 36, 24, "#FEF3C7", "#FFFBEB", "#FCD34D", "#B45309", slices=5, grid=4
    )
    multiline_center(
        draw,
        710,
        345,
        ["t = 0 脉冲图 s0", "s0 = (I + αc)² + βc", "[Level 1 → 2]"],
        [font(13.5, True), font(12.5), font(12, True)],
        ["#92400E", "#0F172A", "#D97706"],
    )

    # soft reset arrow between s0 and s1
    draw_arrow(draw, (775, 255), (890, 255), color="#B45309", width=2.4, head=9)
    multiline_center(
        draw,
        832,
        218,
        ["软重置 (0 Level)", "v1 = 2I - s0"],
        [font(12, True), font(12.5, True)],
        ["#B45309", "#0F172A"],
    )

    # s1 spike tensor
    s1_a = draw_tensor_3d(
        draw, 975, 255, 76, 76, 36, 24, "#FDE68A", "#FEF9C3", "#F59E0B", "#B45309", slices=5, grid=4
    )
    multiline_center(
        draw,
        990,
        345,
        ["t = 1 脉冲图 s1", "s1 = (v1 + αc)² + βc", "[Level 2 → 3]"],
        [font(13.5, True), font(12.5), font(12, True)],
        ["#92400E", "#0F172A", "#D97706"],
    )

    # Bottom sum badge inside IF
    draw.rounded_rectangle([s(635), s(392), s(1090), s(426)], radius=s(8), fill="#FFFFFF", outline="#D97706", width=s(1.6))
    text_center(draw, 862, 409, "时间步平均发放率：A = (s0 + s1) / 2   （1/2 系数吸收至 FC 权重）", font(13, True), fill="#78350F")

    draw_arrow(draw, (538, cy_a), (583, cy_a), color="#1E293B", width=2.5)

    # 4. Output Spike-Rate Tensor A
    act_a = draw_tensor_3d(
        draw, 1255, cy_a, 86, 86, 40, 26, "#E0E7FF", "#EEF2FF", "#A5B4FC", "#4338CA", slices=6, grid=4
    )
    draw_arrow(draw, (1140, cy_a), (1208, cy_a), color="#1E293B", width=2.5)
    multiline_center(
        draw,
        1272,
        405,
        ["脉冲率特征图 A", "8×14×14 / 16×16×16", "（保留完整空间分辨率）"],
        [font(14.5, True), font(12.5), font(12)],
        ["#4338CA", "#334155", "#64748B"],
    )

    # 5. Flatten + FC -> 1x10
    fc_in_a = draw_fc_vector(draw, 1475, cy_a, 24, 185, 10, fill="#E0E7FF", outline="#4338CA")
    fc_out_a = draw_fc_vector(draw, 1655, cy_a, 28, 150, 10, fill="#DCFCE7", outline="#15803D", highlight_idx=2)

    # Connect A -> Flatten -> FC Out
    draw_arrow(draw, (1345, cy_a), (1458, cy_a), color="#4338CA", width=2.2)
    text_center(draw, 1400, cy_a - 18, "Flatten", font(12.5, True), fill="#4338CA")

    # Dense FC lines (stylized clean lines)
    for iy in (fc_in_a["y0"] + 12, cy_a - 35, cy_a + 35, fc_in_a["y1"] - 12):
        for oy in (fc_out_a["y0"] + 10, cy_a, fc_out_a["y1"] - 10):
            draw.line([(s(fc_in_a["x1"]), s(iy)), (s(fc_out_a["x0"]), s(oy))], fill="#94A3B8", width=s(1.0))

    multiline_center(
        draw,
        1565,
        152,
        ["Linear (FC)", "1568 / 4096 → 10", "[Level 3 → 4]"],
        [font(14, True), font(12.5), font(12.5, True)],
        ["#4338CA", "#475569", "#4338CA"],
    )
    multiline_center(
        draw,
        1655,
        405,
        ["10 类 Logit", "Argmax 输出", "MNIST: 97.23%"],
        [font(14.5, True), font(12.5), font(12.5, True)],
        ["#15803D", "#334155", "#15803D"],
    )

    # =========================================================================
    # PANEL (b): LowDepth-N16384 (2-Conv + 2-Step IF + FC, depth=7)
    # =========================================================================
    draw_panel_box(
        draw,
        (30, 540, 1770, 1036),
        "(b) LowDepth-N16384 网络结构（2-Conv + 2-Step IF + FC）",
        "CKKS: N = 16384, depth = 7, 40/32 bit, HYBRID KeySwitch  |  高精度双层卷积",
    )

    cy_b = 795

    # 1. Input Tensor
    in_b = draw_tensor_3d(
        draw, 130, cy_b, 116, 116, 15, 11, "#DBEAFE", "#EFF6FF", "#93C5FD", "#1D4ED8", slices=3, grid=6
    )
    multiline_center(
        draw,
        136,
        922,
        ["输入图像 X", "1×28×28 / 3×32×32"],
        [font(14.5, True), font(12.5)],
        ["#1E3A5F", "#334155"],
    )

    # 2. Conv1+BN -> I1
    c1_b = draw_tensor_3d(
        draw, 375, cy_b, 86, 86, 36, 24, "#CCFBF1", "#F0FDFA", "#5EEAD4", "#0F766E", slices=5, grid=4
    )
    draw_conv_projection(draw, in_b, c1_b, win_size=24, color="#DC2626")
    multiline_center(
        draw,
        260,
        665,
        ["Conv1 (3×3, s=2)", "+ BN 融合", "[Level 0 → 1]"],
        [font(13.5, True), font(12), font(12, True)],
        ["#0F766E", "#475569", "#0F766E"],
    )
    multiline_center(
        draw,
        390,
        922,
        ["电流特征图 I1", "8×14×14 / 16×16×16"],
        [font(14, True), font(12.5)],
        ["#0F766E", "#334155"],
    )

    # 3. IF1 (T=2) -> A1
    draw.rounded_rectangle([s(480), s(740), s(620), s(850)], radius=s(10), fill="#FFFBEB", outline="#D97706", width=s(2))
    multiline_center(
        draw,
        550,
        795,
        ["IF1 (T=2)", "leak=1.0", "(v+α1)²+β1", "[Level 1 → 3]"],
        [font(14, True), font(12), font(12.5, True), font(12, True)],
        ["#B45309", "#475569", "#0F172A", "#D97706"],
    )
    draw_arrow(draw, (458, cy_b), (478, cy_b), color="#1E293B", width=2.2)

    a1_b = draw_tensor_3d(
        draw, 725, cy_b, 86, 86, 36, 24, "#FEF3C7", "#FFFBEB", "#FCD34D", "#B45309", slices=5, grid=4
    )
    draw_arrow(draw, (620, cy_b), (678, cy_b), color="#1E293B", width=2.2)
    multiline_center(
        draw,
        740,
        922,
        ["第 1 层脉冲率 A1", "8×14×14 / 16×16×16"],
        [font(14, True), font(12.5)],
        ["#B45309", "#334155"],
    )

    # 4. Conv2+BN -> I2 (zero repacking stride=2*lanes)
    c2_b = draw_tensor_3d(
        draw, 975, cy_b, 62, 62, 54, 34, "#CCFBF1", "#F0FDFA", "#2DD4BF", "#0F766E", slices=8, grid=3
    )
    draw_conv_projection(draw, a1_b, c2_b, win_size=22, color="#DC2626")
    multiline_center(
        draw,
        855,
        665,
        ["Conv2 (3×3, s=2)", "+ BN 融合（零重排）", "[Level 3 → 4]"],
        [font(13.5, True), font(12), font(12, True)],
        ["#0F766E", "#475569", "#0F766E"],
    )
    multiline_center(
        draw,
        998,
        922,
        ["电流特征图 I2", "16×7×7 / 32×8×8"],
        [font(14, True), font(12.5)],
        ["#0F766E", "#334155"],
    )

    # 5. IF2 (T=2) -> A2
    draw.rounded_rectangle([s(1095), s(740), s(1235), s(850)], radius=s(10), fill="#FFFBEB", outline="#D97706", width=s(2))
    multiline_center(
        draw,
        1165,
        795,
        ["IF2 (T=2)", "leak=1.0", "(v+α2)²+β2", "[Level 4 → 6]"],
        [font(14, True), font(12), font(12.5, True), font(12, True)],
        ["#B45309", "#475569", "#0F172A", "#D97706"],
    )
    draw_arrow(draw, (1064, cy_b), (1093, cy_b), color="#1E293B", width=2.2)

    a2_b = draw_tensor_3d(
        draw, 1335, cy_b, 62, 62, 54, 34, "#E0E7FF", "#EEF2FF", "#818CF8", "#4338CA", slices=8, grid=3
    )
    draw_arrow(draw, (1235, cy_b), (1298, cy_b), color="#1E293B", width=2.2)
    multiline_center(
        draw,
        1358,
        922,
        ["第 2 层脉冲率 A2", "16×7×7 / 32×8×8"],
        [font(14, True), font(12.5)],
        ["#4338CA", "#334155"],
    )

    # 6. Flatten + FC -> 1x10
    fc_in_b = draw_fc_vector(draw, 1515, cy_b, 22, 170, 10, fill="#E0E7FF", outline="#4338CA")
    fc_out_b = draw_fc_vector(draw, 1675, cy_b, 28, 146, 10, fill="#DCFCE7", outline="#15803D", highlight_idx=5)

    draw_arrow(draw, (1425, cy_b), (1498, cy_b), color="#4338CA", width=2.2)
    text_center(draw, 1462, cy_b - 18, "Flatten", font(12, True), fill="#4338CA")

    for iy in (fc_in_b["y0"] + 12, cy_b - 32, cy_b + 32, fc_in_b["y1"] - 12):
        for oy in (fc_out_b["y0"] + 10, cy_b, fc_out_b["y1"] - 10):
            draw.line([(s(fc_in_b["x1"]), s(iy)), (s(fc_out_b["x0"]), s(oy))], fill="#94A3B8", width=s(1.0))

    multiline_center(
        draw,
        1595,
        665,
        ["Linear (FC)", "784 / 2048 → 10", "[Level 6 → 7]"],
        [font(13.5, True), font(12), font(12, True)],
        ["#4338CA", "#475569", "#4338CA"],
    )
    multiline_center(
        draw,
        1675,
        922,
        ["10 类 Logit", "MNIST 98.34%", "CIFAR-10 68.75%"],
        [font(14, True), font(12, True), font(12, True)],
        ["#15803D", "#15803D", "#15803D"],
    )

    # Bottom comparison strip
    draw.rounded_rectangle([s(55), s(972), s(1745), s(1014)], radius=s(8), fill="#F1F5F9", outline="#CBD5E1", width=s(1.2))
    text_center(
        draw,
        900,
        993,
        "注：两套结构均取消末层平均池化与硬权重截断，以 BN 融合 + 无泄漏 2 步 IF + 配方二次激活兼顾高精度与极低乘法深度（明密文一致率均 100.00%）",
        font(13, True),
        fill="#1E3A5F",
    )

    final_img = img.resize((W // 2, H // 2), Image.Resampling.LANCZOS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_png, dpi=(300, 300))
    print(f"Saved {out_png} ({final_img.size[0]}x{final_img.size[1]})")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    build_architecture_diagram(project_root / "docs" / "figures" / "snn_network_architecture.png")

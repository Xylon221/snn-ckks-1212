from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


SCALE = 2
W, H = 1800 * SCALE, 1120 * SCALE

FONT_REG_PATH = "/mnt/c/Windows/Fonts/msyh.ttc"
FONT_BOLD_PATH = "/mnt/c/Windows/Fonts/msyhbd.ttc"


def font(size, bold=False):
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    return ImageFont.truetype(path, int(size * SCALE))


def s(val):
    return int(round(val * SCALE))


def rounded_box(draw, xy, radius=12, fill="#FFFFFF", outline="#334155", width=2):
    x0, y0, x1, y1 = [s(v) for v in xy]
    draw.rounded_rectangle([x0, y0, x1, y1], radius=s(radius), fill=fill, outline=outline, width=s(width))


def dashed_box(draw, xy, radius=14, fill="#F8FAFC", outline="#64748B", width=2, dash=10, gap=6):
    x0, y0, x1, y1 = [s(v) for v in xy]
    draw.rounded_rectangle([x0, y0, x1, y1], radius=s(radius), fill=fill, outline=None)
    # Draw dashed rectangle border
    d, g, w = s(dash), s(gap), s(width)
    # top & bottom
    x = x0 + s(radius)
    while x < x1 - s(radius):
        nx = min(x + d, x1 - s(radius))
        draw.line([(x, y0), (nx, y0)], fill=outline, width=w)
        draw.line([(x, y1), (nx, y1)], fill=outline, width=w)
        x += d + g
    # left & right
    y = y0 + s(radius)
    while y < y1 - s(radius):
        ny = min(y + d, y1 - s(radius))
        draw.line([(x0, y), (x0, ny)], fill=outline, width=w)
        draw.line([(x1, y), (x1, ny)], fill=outline, width=w)
        y += d + g
    # corners (solid small arcs approximated by short lines)
    r = s(radius)
    draw.arc([x0, y0, x0 + 2 * r, y0 + 2 * r], 180, 270, fill=outline, width=w)
    draw.arc([x1 - 2 * r, y0, x1, y0 + 2 * r], 270, 360, fill=outline, width=w)
    draw.arc([x0, y1 - 2 * r, x0 + 2 * r, y1], 90, 180, fill=outline, width=w)
    draw.arc([x1 - 2 * r, y1 - 2 * r, x1, y1], 0, 90, fill=outline, width=w)


def arrow(draw, p1, p2, color="#334155", width=2.5, head=11):
    x1, y1 = s(p1[0]), s(p1[1])
    x2, y2 = s(p2[0]), s(p2[1])
    draw.line([(x1, y1), (x2, y2)], fill=color, width=s(width))
    import math

    angle = math.atan2(y2 - y1, x2 - x1)
    hl = s(head)
    hw = s(head * 0.55)
    p_left = (x2 - hl * math.cos(angle) + hw * math.sin(angle), y2 - hl * math.sin(angle) - hw * math.cos(angle))
    p_right = (x2 - hl * math.cos(angle) - hw * math.sin(angle), y2 - hl * math.sin(angle) + hw * math.cos(angle))
    draw.polygon([(x2, y2), p_left, p_right], fill=color)


def text_center(draw, cx, cy, text, fnt, fill="#0F172A"):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((s(cx) - tw / 2 - bbox[0], s(cy) - th / 2 - bbox[1]), text, font=fnt, fill=fill)


def multiline_center(draw, cx, cy, lines, fonts, fill="#0F172A", line_gap=6):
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
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    rounded_box(draw, (x0, y0, x1, y1), radius=h / 2, fill=fill, outline=fill, width=1)
    text_center(draw, cx, cy, text, fnt or font(13, bold=True), fill=text_fill)


def build_diagram(out_png: Path):
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Palette (Academic IEEE / Clean Slate-Blue-Teal-Amber)
    C_NAVY = "#1E3A5F"
    C_BLUE_BG = "#EFF6FF"
    C_BLUE_BD = "#2563EB"
    C_TEAL_BG = "#F0FDFA"
    C_TEAL_BD = "#0D9488"
    C_AMBER_BG = "#FFFBEB"
    C_AMBER_BD = "#D97706"
    C_INDIGO_BG = "#EEF2FF"
    C_INDIGO_BD = "#4F46E5"
    C_GREEN_BG = "#F0FDF4"
    C_GREEN_BD = "#16A34A"
    C_SLATE_BG = "#F8FAFC"
    C_SLATE_BD = "#64748B"
    C_TEXT = "#0F172A"
    C_SUB = "#475569"

    # =========================================================================
    # PANEL (a): Low-Depth IF-SNN Architecture & BN Fusion
    # =========================================================================
    dashed_box(draw, (30, 26, 1770, 445), radius=16, fill="#FAFBFD", outline="#94A3B8", width=2)
    pill(draw, 250, 52, 400, 32, "(a) 低深度 IF-SNN 模型结构与 BN 融合导出", fill=C_NAVY, fnt=font(16, bold=True))
    text_center(
        draw,
        1340,
        52,
        "UltraLight (N=8192, depth=4): 1-Conv + 2-Step IF + FC   |   LowDepth (N=16384, depth=7): 串联第 2 组 Conv+IF",
        font(13, bold=False),
        fill=C_SUB,
    )

    # 1. Input Image
    rounded_box(draw, (60, 125, 240, 330), radius=12, fill=C_BLUE_BG, outline=C_BLUE_BD, width=2.2)
    multiline_center(
        draw,
        150,
        228,
        [
            "输入图像 X",
            "像素归一化 [0, 1]",
            "",
            "MNIST / FMNIST:",
            "1 × 28 × 28",
            "CIFAR-10:",
            "3 × 32 × 32",
        ],
        [font(17, True), font(13), font(6), font(13, True), font(14), font(13, True), font(14)],
        [C_NAVY, C_SUB, C_SUB, C_BLUE_BD, C_TEXT, C_BLUE_BD, C_TEXT],
        line_gap=6,
    )

    # 2. Conv + BN Fusion
    dashed_box(draw, (285, 100, 610, 355), radius=14, fill=C_TEAL_BG, outline=C_TEAL_BD, width=2)
    text_center(draw, 447, 122, "卷积与批归一化融合模块", font(15, True), fill=C_TEAL_BD)

    rounded_box(draw, (310, 148, 585, 222), radius=10, fill="#FFFFFF", outline=C_TEAL_BD, width=2)
    multiline_center(
        draw,
        447,
        185,
        ["Conv2d (3×3, stride=2, pad=1)", "输出通道 C = 8 (MNIST) / 16 (CIFAR-10)"],
        [font(15, True), font(12.5)],
        [C_TEXT, C_SUB],
        line_gap=5,
    )

    rounded_box(draw, (310, 246, 585, 316), radius=10, fill="#FFFFFF", outline=C_TEAL_BD, width=1.8)
    multiline_center(
        draw,
        447,
        281,
        ["BatchNorm2d (训练期稳尺度)", "导出期等价吸收至 W', b'（推理 0 深度）"],
        [font(14.5, True), font(12.5)],
        [C_TEXT, C_TEAL_BD],
        line_gap=5,
    )
    arrow(draw, (447, 222), (447, 244), color=C_TEAL_BD, width=2, head=9)
    pill(draw, 447, 340, 150, 24, "消耗深度：1 Level", fill=C_TEAL_BD, fnt=font(12, True))

    arrow(draw, (240, 228), (283, 228), color=C_NAVY, width=2.5)

    # 3. 2-Step IF Spiking Module (T=2, leak=1.0)
    dashed_box(draw, (670, 92, 1345, 368), radius=14, fill=C_AMBER_BG, outline=C_AMBER_BD, width=2)
    text_center(
        draw,
        1007,
        114,
        "2 步无泄漏 IF 脉冲神经元展开（T=2, leak=1.0, 每通道可学习配方二次激活）",
        font(15, True),
        fill="#B45309",
    )

    # Step 1 box
    rounded_box(draw, (695, 140, 955, 290), radius=10, fill="#FFFFFF", outline=C_AMBER_BD, width=2)
    multiline_center(
        draw,
        825,
        215,
        [
            "时间步 t = 0",
            "v0 = I",
            "s0 = (v0 + αc)² + βc",
            "EvalSquare（仅 1 Level）",
        ],
        [font(15, True), font(14), font(15, True), font(12.5, True)],
        ["#B45309", C_TEXT, C_NAVY, C_AMBER_BD],
        line_gap=8,
    )

    # Soft reset box
    rounded_box(draw, (985, 165, 1110, 265), radius=10, fill="#FEF3C7", outline=C_AMBER_BD, width=1.8)
    multiline_center(
        draw,
        1047,
        215,
        ["软重置", "v1 = v0 - s0 + I", "纯加减", "(0 Level)"],
        [font(14, True), font(13, True), font(12), font(12, True)],
        ["#92400E", C_TEXT, C_SUB, "#B45309"],
        line_gap=5,
    )

    # Step 2 box
    rounded_box(draw, (1140, 140, 1325, 290), radius=10, fill="#FFFFFF", outline=C_AMBER_BD, width=2)
    multiline_center(
        draw,
        1232,
        215,
        [
            "时间步 t = 1",
            "s1 = (v1 + αc)² + βc",
            "EvalSquare",
            "（仅 1 Level）",
        ],
        [font(15, True), font(14.5, True), font(12.5, True), font(12.5, True)],
        ["#B45309", C_NAVY, C_AMBER_BD, C_AMBER_BD],
        line_gap=8,
    )

    # Accumulation bar inside IF
    rounded_box(draw, (775, 308, 1265, 352), radius=10, fill="#FFFFFF", outline="#B45309", width=1.8)
    text_center(
        draw,
        1020,
        330,
        "发放率累积：A = s0 + s1 （1/T 因子吸收至读出权重，0 Level）",
        font(13.5, True),
        fill=C_TEXT,
    )

    arrow(draw, (610, 215), (693, 215), color=C_NAVY, width=2.5)
    text_center(draw, 642, 195, "电流 I", font(13, True), fill=C_NAVY)
    arrow(draw, (955, 215), (983, 215), color=C_AMBER_BD, width=2.2, head=9)
    arrow(draw, (1110, 215), (1138, 215), color=C_AMBER_BD, width=2.2, head=9)
    arrow(draw, (825, 290), (885, 308), color="#B45309", width=2, head=8)
    arrow(draw, (1232, 290), (1155, 308), color="#B45309", width=2, head=8)

    # 4. Readout FC + Argmax
    rounded_box(draw, (1405, 135, 1740, 325), radius=12, fill=C_INDIGO_BG, outline=C_INDIGO_BD, width=2.2)
    multiline_center(
        draw,
        1572,
        215,
        [
            "全连接分类读出 (Readout FC)",
            "Flatten → Linear (C×H/2×W/2 → 10)",
            "权重已融合 1/T 缩放因子",
            "",
            "输出 10 类 Logit → Argmax 预测",
        ],
        [font(16, True), font(13.5), font(12.5), font(4), font(14, True)],
        [C_INDIGO_BD, C_TEXT, C_SUB, C_SUB, C_NAVY],
        line_gap=7,
    )
    pill(draw, 1572, 302, 150, 24, "消耗深度：1 Level", fill=C_INDIGO_BD, fnt=font(12, True))

    arrow(draw, (1345, 230), (1403, 230), color=C_NAVY, width=2.5)
    text_center(draw, 1374, 210, "特征 A", font(12.5, True), fill=C_NAVY)

    # Bottom summary note in panel (a)
    rounded_box(draw, (60, 382, 1740, 426), radius=8, fill="#F1F5F9", outline="#CBD5E1", width=1.2)
    text_center(
        draw,
        900,
        404,
        "总乘法深度分析：UltraLight-N8192 = Conv1(1) + IF(2) + FC(1) = 4 级（实测准确率：MNIST 97.23% / Fashion-MNIST 87.24% / CIFAR-10 61.24%）  |  LowDepth-N16384 = 7 级（98.34% / 88.96% / 68.75%）",
        font(13, True),
        fill=C_NAVY,
    )

    # =========================================================================
    # PANEL (b): OpenFHE CKKS Encrypted Inference End-to-End Pipeline
    # =========================================================================
    dashed_box(draw, (30, 470, 1770, 1090), radius=16, fill="#FAFBFD", outline="#94A3B8", width=2)
    pill(
        draw,
        345,
        498,
        590,
        32,
        "(b) 基于 OpenFHE CKKS 的密文推理全流程框架（N=8192, 128-bit 安全）",
        fill=C_NAVY,
        fnt=font(16, bold=True),
    )

    # Offline Precomputation Bar (Top of Cloud)
    rounded_box(draw, (415, 535, 1385, 610), radius=10, fill="#F1F5F9", outline="#475569", width=1.8)
    multiline_center(
        draw,
        900,
        572,
        [
            "离线模型准备与明文预编码（仅推理前执行一次，不计入单批延迟）",
            "BN 融合权重 W', b', W_FC → 按精确层级 (Level 0 / Level 3) 预编码 MakeCKKSPackedPlaintext + 零权重 / 无效 Tap 自动跳过",
        ],
        [font(14.5, True), font(12.5)],
        [C_NAVY, C_SUB],
        line_gap=5,
    )

    # Client Left: Encryption
    dashed_box(draw, (55, 635, 345, 975), radius=14, fill=C_BLUE_BG, outline=C_BLUE_BD, width=2)
    pill(draw, 200, 658, 190, 26, "客户端（本地加密）", fill=C_BLUE_BD, fnt=font(13.5, True))

    rounded_box(draw, (78, 690, 322, 780), radius=10, fill="#FFFFFF", outline=C_BLUE_BD, width=1.8)
    multiline_center(
        draw,
        200,
        735,
        ["多图交错打包 (SIMD)", "lanes = 4 张图交错排布", "总槽数 slots = 4096"],
        [font(14.5, True), font(13), font(12.5)],
        [C_TEXT, C_BLUE_BD, C_SUB],
        line_gap=5,
    )

    rounded_box(draw, (78, 808, 322, 945), radius=10, fill="#FFFFFF", outline=C_BLUE_BD, width=1.8)
    multiline_center(
        draw,
        200,
        876,
        [
            "CKKS 编码与公钥加密",
            "环维数 N = 8192",
            "模数位宽 36 / 30 bit",
            "密钥切换：BV (Digit=10)",
            "输出密文 ct_in (Level 0)",
        ],
        [font(14.5, True), font(13), font(13), font(12.5), font(13, True)],
        [C_TEXT, C_SUB, C_SUB, C_SUB, C_BLUE_BD],
        line_gap=5,
    )
    arrow(draw, (200, 780), (200, 806), color=C_BLUE_BD, width=2.2, head=9)

    # Cloud Server Middle: Encrypted Evaluation
    dashed_box(draw, (390, 635, 1410, 975), radius=14, fill="#FFFFFF", outline="#334155", width=2.2)
    pill(
        draw,
        900,
        658,
        460,
        26,
        "云端服务器：全密文前向计算（外层通道 / 类别级 OpenMP 8 核并行）",
        fill="#334155",
        fnt=font(13.5, True),
    )

    # Stage 1: Hoisted Rotation + Conv
    rounded_box(draw, (415, 695, 725, 915), radius=10, fill=C_TEAL_BG, outline=C_TEAL_BD, width=2)
    multiline_center(
        draw,
        570,
        795,
        [
            "① 同态卷积层",
            "EvalFastRotationPrecompute",
            "（单密文共享 1 次预分解）",
            "↓",
            "8 方向并行 EvalFastRotation",
            "↓",
            "非零掩码明密文乘加 + 偏置",
            "EvalMult(ct, pt) + EvalAdd(b')",
        ],
        [
            font(15.5, True),
            font(13, True),
            font(12),
            font(13, True),
            font(13),
            font(13, True),
            font(13),
            font(12.5, True),
        ],
        [C_TEAL_BD, C_NAVY, C_SUB, C_TEAL_BD, C_TEXT, C_TEAL_BD, C_TEXT, C_NAVY],
        line_gap=5,
    )

    # Stage 2: 2-Step Encrypted IF
    rounded_box(draw, (755, 695, 1055, 915), radius=10, fill=C_AMBER_BG, outline=C_AMBER_BD, width=2)
    multiline_center(
        draw,
        905,
        795,
        [
            "② 2 步密文 IF 脉冲层",
            "C 通道外层 OpenMP 并行",
            "t=0: EvalSquare(v0 + αc) + βc",
            "↓",
            "软重置：EvalSub + EvalAdd",
            "（无泄漏，0 乘法深度）",
            "↓",
            "t=1: EvalSquare(v1 + αc) + βc",
            "累积输出：EvalAdd(s0, s1)",
        ],
        [
            font(15.5, True),
            font(12.5, True),
            font(13),
            font(12, True),
            font(13),
            font(12),
            font(12, True),
            font(13),
            font(12.5, True),
        ],
        ["#B45309", C_NAVY, C_TEXT, C_AMBER_BD, C_TEXT, C_SUB, C_AMBER_BD, C_TEXT, C_NAVY],
        line_gap=4,
    )

    # Stage 3: Encrypted Readout + Tree Rotation
    rounded_box(draw, (1085, 695, 1385, 915), radius=10, fill=C_INDIGO_BG, outline=C_INDIGO_BD, width=2)
    multiline_center(
        draw,
        1235,
        795,
        [
            "③ 密文全连接读出层",
            "10 类别外层 OpenMP 并行",
            "通道加权累加：EvalMult(pt_fc)",
            "↓",
            "树形循环移位求和",
            "9 步 EvalRotate (shift=2·4…512·4)",
            "↓",
            "加分类偏置 EvalAdd(b_fc)",
            "输出 10 条分类密文 ct_out",
        ],
        [
            font(15.5, True),
            font(12.5, True),
            font(13),
            font(12, True),
            font(13.5, True),
            font(12),
            font(12, True),
            font(13),
            font(12.5, True),
        ],
        [C_INDIGO_BD, C_NAVY, C_TEXT, C_INDIGO_BD, C_TEXT, C_SUB, C_INDIGO_BD, C_TEXT, C_NAVY],
        line_gap=4,
    )

    # Level Badges under each cloud stage
    pill(draw, 570, 945, 190, 26, "Level 0 → Level 1", fill=C_TEAL_BD, fnt=font(12.5, True))
    pill(draw, 905, 945, 225, 26, "Level 1 → Level 2 → Level 3", fill="#D97706", fnt=font(12.5, True))
    pill(draw, 1235, 945, 190, 26, "Level 3 → Level 4", fill=C_INDIGO_BD, fnt=font(12.5, True))

    # Client Right: Decryption
    dashed_box(draw, (1455, 635, 1745, 975), radius=14, fill=C_GREEN_BG, outline=C_GREEN_BD, width=2)
    pill(draw, 1600, 658, 190, 26, "客户端（本地解密）", fill=C_GREEN_BD, fnt=font(13.5, True))

    rounded_box(draw, (1478, 695, 1722, 815), radius=10, fill="#FFFFFF", outline=C_GREEN_BD, width=1.8)
    multiline_center(
        draw,
        1600,
        755,
        [
            "私钥解密与解码",
            "Decrypt(sk, ct_out[0..9])",
            "仅提取前 4 槽 Logit 分数",
            "MAE ≈ 1e-5 ~ 3e-5",
        ],
        [font(14.5, True), font(12.5), font(12.5), font(12.5, True)],
        [C_TEXT, C_SUB, C_SUB, C_GREEN_BD],
        line_gap=6,
    )

    rounded_box(draw, (1478, 845, 1722, 945), radius=10, fill="#FFFFFF", outline=C_GREEN_BD, width=1.8)
    multiline_center(
        draw,
        1600,
        895,
        [
            "明文 Argmax 分类",
            "4 张图像预测类别输出",
            "明密文一致率：100.00%",
        ],
        [font(15, True), font(13), font(13, True)],
        [C_NAVY, C_TEXT, C_GREEN_BD],
        line_gap=6,
    )
    arrow(draw, (1600, 815), (1600, 843), color=C_GREEN_BD, width=2.2, head=9)

    # Arrows connecting Client -> Cloud -> Stages -> Client & Offline Precompute
    arrow(draw, (345, 805), (413, 805), color=C_NAVY, width=2.8, head=11)
    pill(draw, 368, 775, 48, 22, "ct_in", fill="#EFF6FF", text_fill=C_BLUE_BD, fnt=font(12, True))

    arrow(draw, (725, 805), (753, 805), color=C_NAVY, width=2.5, head=10)
    arrow(draw, (1055, 805), (1083, 805), color=C_NAVY, width=2.5, head=10)

    arrow(draw, (1385, 805), (1476, 805), color=C_NAVY, width=2.8, head=11)
    pill(draw, 1432, 775, 56, 22, "ct_out", fill="#EEF2FF", text_fill=C_INDIGO_BD, fnt=font(12, True))

    # Offline precompute arrows down to Conv and Readout
    arrow(draw, (570, 610), (570, 693), color="#475569", width=2, head=9)
    arrow(draw, (1235, 610), (1235, 693), color="#475569", width=2, head=9)

    # Bottom Performance Strip in panel (b)
    rounded_box(draw, (55, 1002, 1745, 1068), radius=10, fill="#0F172A", outline="#0F172A", width=1)
    multiline_center(
        draw,
        900,
        1035,
        [
            "实测端到端密文性能（WSL CPU 8 线程，N=8192，128-bit 安全，100 图分层测试集）",
            "MNIST: 41.3 ms/图 (140 ms/批, 97.23%)   |   Fashion-MNIST: 43.7 ms/图 (150 ms/批, 87.24%)   |   CIFAR-10: 106.1 ms/图 (397 ms/批, 61.24%)   |   单批延迟较基线降低 63×–70×",
        ],
        [font(13.5, True), font(13)],
        ["#93C5FD", "#FFFFFF"],
        line_gap=6,
    )

    # Downsample 2x with LANCZOS for crisp anti-aliased 300-DPI-ready output
    final_img = img.resize((W // 2, H // 2), Image.Resampling.LANCZOS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_png, dpi=(300, 300))
    print(f"Saved {out_png} ({final_img.size[0]}x{final_img.size[1]})")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    build_diagram(project_root / "docs" / "figures" / "snn_ckks_framework.png")

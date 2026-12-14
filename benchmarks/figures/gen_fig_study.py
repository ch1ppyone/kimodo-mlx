"""Build the four-page vector report from measured JSON. Requires Matplotlib 3.10."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.transforms import Bbox

INK, MUTED, GRID = "#142b3c", "#40566a", "#dce6eb"
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#008664"
NAMES = ("SOMA RP", "ArdyRep")
STYLE = [(BLUE, "o"), (ORANGE, "D")]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "kimodo-study",
    }
)


def label(f, x, y, s, size=9, color=INK, bold=False, **kw):
    return f.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal", va="top", **kw)


def rule(f, y):
    f.add_artist(Line2D([0.075, 0.925], [y, y], color=GRID, lw=0.8, transform=f.transFigure))


def page(num, title, lead):
    f = plt.figure(figsize=(8.27, 11.69))
    label(f, 0.075, 0.956, "KIMODO  /  MLX     +     SOMA 1.2", 9, BLUE, True)
    label(f, 0.925, 0.956, DEVICE, 8, MUTED, True, ha="right")
    rule(f, 0.933)
    label(f, 0.075, 0.911, title, 22, INK, True)
    label(f, 0.075, 0.869, lead, 10, MUTED, linespacing=1.5)
    rule(f, 0.062)
    label(
        f,
        0.075,
        0.048,
        PLATFORM,
        7.6,
        MUTED,
    )
    label(f, 0.925, 0.048, f"{num}   /   4", 8, INK, True, ha="right")
    return f


def legend(f, names, y):
    for x, name, (color, marker) in zip([0.075, 0.34], names, STYLE, strict=True):
        f.add_artist(
            Line2D([x + 0.006], [y - 0.006], marker=marker, ms=5, color=color, transform=f.transFigure)
        )
        label(f, x + 0.021, y, name, 8, MUTED, True)


def table(f, top, columns, lines, gap=0.024):
    for x, title in columns:
        label(f, x, top, title, 8, MUTED, True)
    rule(f, top - 0.017)
    for i, values in enumerate(lines):
        for j, ((x, _), value) in enumerate(zip(columns, values, strict=True)):
            label(f, x, top - 0.027 - i * gap, value, 9, INK, j == 0)


def accuracy(stats, rows):
    f = page(
        1,
        "How closely do the motions agree?",
        "50 prompts × 2 checkpoints. Each pair starts from identical noise. Motion runs in FP32\n"
        "at 30 Hz for 15 diffusion steps, without constraints, correction or retargeting.",
    )
    label(f, 0.075, 0.809, "01    Mean joint distance per clip", 12, INK, True)
    legend(f, NAMES, 0.779)
    ax = f.add_axes([0.27, 0.555, 0.638, 0.196])
    ax.set_xscale("log")
    modes = ["shared", "bf16", "fp32"]
    ax.set_yticks(
        [2, 1, 0], ["Shared vector\n50 per model", "BF16 text\n50 per model", "FP32 text\n50 per model"]
    )
    ax.tick_params(length=0, pad=7)
    ax.set_ylim(-0.5, 2.5)
    ax.grid(axis="x")
    ax.axvline(1, lw=1.3, ls="--", color=INK)
    for j, key in enumerate(stats):
        for n, mode in enumerate(modes):
            data = [r["comparisons"][mode]["joint_mm"] for r in rows[key] if mode in r["comparisons"]]
            y = 2 - n + 0.14 - j * 0.28
            color, marker = STYLE[j]
            ax.scatter(
                data,
                y + np.random.default_rng(42).uniform(-0.07, 0.07, len(data)),
                color=color,
                marker=marker,
                s=10,
                alpha=0.52,
                lw=0,
            )
            ax.scatter(
                median(data), y, s=55, marker=marker, color=color, edgecolor="white", lw=0.9, zorder=3
            )
    ax.set_xlabel("Mean Euclidean distance across frames and 77 joints (mm, log scale)", labelpad=7)
    ax.xaxis.set_major_locator(FixedLocator([0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    label(
        f,
        0.075,
        0.492,
        "Large symbols mark medians. The dashed line marks 1 mm. Each dot represents one clip.",
        8.5,
        MUTED,
    )
    lines = []
    for mode, title in zip(modes, ["Shared", "BF16", "FP32"], strict=True):
        for model, value in zip(NAMES, stats.values(), strict=True):
            r = value["comparisons"][mode]
            mm = r["joint_mm"]
            lines.append(
                [
                    model,
                    title,
                    f"{mm['median']:.4f}",
                    f"{mm['p95']:.4f}",
                    f"{mm['max']:.4f}",
                    f"{r['under_1mm']} / {mm['count']}",
                ]
            )
    table(
        f,
        0.45,
        [
            (0.075, "Checkpoint"),
            (0.253, "Text"),
            (0.391, "Median, mm"),
            (0.54, "P95, mm"),
            (0.67, "Max, mm"),
            (0.815, "Both < 1 mm"),
        ],
        lines,
    )
    label(f, 0.075, 0.257, "How to read the test", 12, INK, True)
    label(
        f,
        0.075,
        0.224,
        "The last column counts clips where both the mean joint distance and mean pelvis distance\n"
        "are below 1 mm. P95 uses nearest rank. For 50 clips this is the 48th sorted value.\n\n"
        "The shared test passes the same PyTorch text vector to both motion generators. The other\n"
        "tests encode each prompt independently using the same premerged BF16 source weights.\n"
        "FP32 changes arithmetic in both encoders. The pilot covered ten inputs. A second run\n"
        "covered the other 40. Distances measure numerical agreement on the tested inputs.\n"
        "They do not measure text alignment or realism.",
        9.2,
        MUTED,
        linespacing=1.45,
    )
    return f


def performance(stats, memory):
    f = page(
        2,
        "Latency and memory on one Mac",
        "Motion timing includes pose reconstruction. Both runtimes use the same text vectors.\n"
        "Model loading, text encoding, export and rendering are excluded from the curves.",
    )
    label(f, 0.075, 0.807, "02    Motion time by clip length", 12, INK, True)
    legend(f, ["MLX · Metal", "PyTorch · CPU"], 0.778)
    for j, (model, record) in enumerate(zip(NAMES, stats.values(), strict=True)):
        ax = f.add_axes([0.134 + 0.442 * j, 0.566, 0.335, 0.16])
        times = record["latency_s"]
        for key, (color, marker) in zip(("mlx-shared", "torch-bf16"), STYLE, strict=True):
            vals = [times[str(n)][key]["median"] for n in range(60, 181, 30)]
            ax.plot(range(2, 7), vals, color=color, marker=marker, lw=1.6, ms=4)
        ax.set_title(model, weight="bold", loc="left", fontsize=10, color=INK)
        ax.set_xticks(range(2, 7))
        ax.set_xlabel("Clip duration (s)")
        if j == 0:
            ax.set_ylabel("Median time (s)")
        ax.grid(axis="y")
        ax.set_ylim(
            0,
            1.1
            * max(
                v["torch-bf16"]["median"]
                for a in stats.values()
                for k, v in a["latency_s"].items()
                if k != "text"
            ),
        )
    label(
        f,
        0.075,
        0.508,
        "Ten clips per point. Different devices and software stacks contribute to the timing difference.",
        8.4,
        MUTED,
    )
    label(f, 0.075, 0.466, "03    Peak process memory and text encoding", 12, INK, True)
    legend(f, ["Resident weights", "Streamed blocks"], 0.438)
    ax = f.add_axes([0.155, 0.225, 0.75, 0.178])
    modes = ["bf16", "fp32", "int8", "int4"]
    x = np.arange(len(modes))
    for j, key in enumerate(("resident", "streamed")):
        values = [memory[m][key]["peak"]["peak_rss_bytes"] / 2**30 for m in modes]
        bars = ax.bar(
            x + (j - 0.5) * 0.34,
            values,
            0.31,
            color=STYLE[j][0],
            hatch="///" if j else "",
            edgecolor="white",
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_ylabel("Peak RSS (GiB)")
    ax.set_xticks(x, [m.upper() for m in modes])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.grid(axis="y")
    lines = []
    for key in ("resident", "streamed"):
        times = [median(c["text_s"] for c in memory[m][key]["calls"] if not c["cached"]) for m in modes]
        lines.append([key.capitalize(), *[f"{v:.3f}" for v in times]])
    table(
        f,
        0.181,
        [(0.075, "New text, s"), (0.283, "BF16"), (0.439, "FP32"), (0.6, "INT8"), (0.76, "INT4")],
        lines,
        gap=0.019,
    )
    label(
        f,
        0.075,
        0.107,
        "Eight fresh processes. Medians use four uncached prompts per configuration. File caching varies.\n"
        "RSS covers the process. MLX active memory is measured separately. No lower-memory Mac was tested.",
        8.3,
        MUTED,
        linespacing=1.35,
    )
    return f


def quality(stats, rows):
    f = page(
        3,
        "Compression and foot contact",
        "INT8 and INT4 change the text encoder only. Each clip is paired with its MLX BF16 run.\n"
        "Measurements use the same seed, duration, checkpoint and FP32 motion settings.",
    )
    label(f, 0.075, 0.807, "04    How much does quantization change the motion?", 12, INK, True)
    legend(f, NAMES, 0.778)
    ax = f.add_axes([0.21, 0.586, 0.68, 0.155])
    ax.set_xscale("log")
    for j, key in enumerate(stats):
        color, mark = STYLE[j]
        for n, mode in enumerate(("int8", "int4")):
            values = [r["comparisons"][mode]["joint_mm"] for r in rows[key]]
            y = 1 - n + 0.14 - 0.28 * j
            ax.scatter(
                values,
                y + np.random.default_rng(42).uniform(-0.08, 0.08, len(values)),
                color=color,
                marker=mark,
                s=11,
                alpha=0.52,
                lw=0,
            )
            ax.scatter(
                median(values), y, s=55, marker=mark, color=color, edgecolor="white", lw=0.9, zorder=3
            )
    ax.set_yticks([1, 0], ["INT8", "INT4"])
    ax.tick_params(length=0, pad=8)
    ax.grid(axis="x")
    ax.set_ylim(-0.45, 1.45)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100, 1000, 10000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    ax.set_xlabel("Mean joint displacement relative to MLX BF16 (mm, log scale)", labelpad=7)
    lines = []
    for mode in ("int8", "int4"):
        for name, record in zip(NAMES, stats.values(), strict=True):
            values = record["comparisons"][mode]
            mm = values["joint_mm"]
            lines.append(
                [
                    name,
                    mode.upper(),
                    f"{mm['median']:.2f}",
                    f"{mm['p95']:.2f}",
                    f"{mm['max']:.2f}",
                    f"{values['worst_id']:02d}",
                ]
            )
    table(
        f,
        0.512,
        [
            (0.075, "Checkpoint"),
            (0.253, "Text"),
            (0.391, "Median, mm"),
            (0.54, "P95, mm"),
            (0.67, "Max, mm"),
            (0.815, "Worst ID"),
        ],
        lines,
    )
    label(
        f,
        0.075,
        0.383,
        "Each dot is one clip. Large symbols mark medians. A change in the path can move the entire skeleton.",
        8.2,
        MUTED,
    )
    label(f, 0.075, 0.332, "05    Floor and contact diagnostics", 12, INK, True)
    lines = []
    for name, record in zip(NAMES, stats.values(), strict=True):
        for tag, title in (("torch-bf16", "PyTorch"), ("mlx-bf16", "MLX")):
            q = record["quality"][tag]
            lines.append(
                [
                    name,
                    title,
                    f"{q['contact_clips']} / 50",
                    f"{q['median_slide_cm_s']:.2f}",
                    f"{q['frames_below_1cm']} / {q['total_frames']}",
                    f"{q['max_below_floor_mm']:.2f}",
                ]
            )
    table(
        f,
        0.298,
        [
            (0.075, "Checkpoint"),
            (0.231, "BF16 text"),
            (0.361, "With contact"),
            (0.507, "Slip, cm/s"),
            (0.64, "Below floor"),
            (0.799, "Depth, mm"),
        ],
        lines,
    )
    label(
        f,
        0.075,
        0.164,
        "Slip is the median of clip means for horizontal foot speed during two consecutive predicted\n"
        "contacts. Clips with no such pair are excluded from slip. Below floor counts frames with any\n"
        "joint more than 1 cm under Y = 0. Depth is the deepest joint across all 50 clips.\n"
        "These are diagnostics on skeletons. Contact labels are predictions and there is no shoe mesh.",
        8.9,
        MUTED,
        linespacing=1.5,
    )
    return f


def appendix(stats, rows):
    f = page(
        4,
        "Prompt-level results",
        "Independent BF16 text passes. Each result is a clip mean in millimetres. Orange values\n"
        "reach or exceed 1 mm. The seed equals 42 plus the zero-based prompt ID.",
    )
    columns = [(0.075, "ID"), (0.118, "Duration"), (0.213, "Input"), (0.747, "SOMA RP"), (0.848, "ArdyRep")]
    for x, title in columns:
        label(f, x, 0.812, title, 8, MUTED, True)
    rule(f, 0.796)
    for i, pair in enumerate(zip(*rows.values(), strict=True)):
        y = 0.786 - i * 0.01365
        r = pair[0]
        if i and i % 10 == 0:
            rule(f, y + 0.003)
        for (x, _), text in zip(
            columns[:3], [f"{i:02d}", f"{r['frames'] // 30} s", r["prompt"]], strict=True
        ):
            label(f, x, y, text, 7.05, MUTED if x < 0.2 else INK)
        for j, clip in enumerate(pair):
            v = clip["comparisons"]["bf16"]["joint_mm"]
            label(
                f,
                columns[3 + j][0] + 0.055,
                y,
                f"{v:.4f}",
                7.15,
                ORANGE if v >= 1 else INK,
                v >= 1,
                ha="right",
            )
    label(
        f,
        0.075,
        0.089,
        "Category order  /  Locomotion, gestures, balance, turns, dynamics. All 100 clips are included.",
        8,
        MUTED,
    )
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs/reports"))
    parser.add_argument("--output", type=Path, default=Path("outputs/study/report"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    global DEVICE, PLATFORM
    summary = json.loads((args.data / "study.json").read_text())
    stats = summary["models"]
    PLATFORM = (
        f"MLX {summary['mlx']}  •  Metal GPU      /      NVIDIA Kimodo {summary['reference_commit'][:7]}  •  "
        f"PyTorch {summary['torch']} CPU, {summary['torch_threads']} threads"
    )
    rows = {key: json.loads((args.data / f"study-{key}.json").read_text()) for key in stats}
    memory = json.loads((args.data / "stream-memory.json").read_text())["modes"]
    hardware = memory["bf16"]["resident"]
    DEVICE = f"{hardware['machine']}    /    {hardware['memory_bytes'] / 2**30:g} GiB"
    with PdfPages(
        args.output / "Kimodo-MLX-study.pdf", metadata={"Title": "Kimodo MLX | 50-prompt study"}
    ) as pdf:
        for i, figure in enumerate(
            [
                accuracy(stats, rows),
                performance(stats, memory),
                quality(stats, rows),
                appendix(stats, rows),
            ],
            1,
        ):
            pdf.savefig(figure)
            figure.savefig(args.output / f"page-{i}.png", dpi=300)
            figure.savefig(args.output / f"preview-{i}.png", dpi=105)
            if i == 1:
                # Export only the chart and its legend, without off-canvas page text.
                for artist in figure.texts:
                    artist.set_visible(0.47 < artist.get_position()[1] < 0.82)
                for artist in figure.artists:
                    artist.set_visible(0.47 < artist.get_ydata()[0] < 0.82)
                svg = args.output / "study-overview.svg"
                figure.savefig(
                    svg,
                    bbox_inches=Bbox.from_extents(0.47, 5.48, 7.85, 9.55),
                    metadata={"Date": None},
                )
                lines = [line.rstrip() for line in svg.read_text().splitlines()]
                svg.write_text("\n".join(lines) + "\n")
            plt.close(figure)


if __name__ == "__main__":
    main()

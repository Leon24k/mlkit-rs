"""Regenerate the README images in this folder.

    python assets/make_assets.py

Writes logo.svg, logo.png, social-preview.png and demo.gif. The demo GIF shows the
real source of `crates/mlkit/examples/model_selection_tour.rs` and the output that
`cargo run --release` printed for both examples (pasted below; refresh it when the
examples change). Needs Pillow and the Consolas / Segoe UI fonts (Windows); pass
other TTF paths via MONO / SANS env vars elsewhere.
"""

import os
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
MONO = os.environ.get("MONO", str(FONTS / "consola.ttf"))
MONO_BOLD = os.environ.get("MONO_BOLD", str(FONTS / "consolab.ttf"))
SANS_BOLD = os.environ.get("SANS", str(FONTS / "segoeuib.ttf"))
SANS = os.environ.get("SANS_REGULAR", str(FONTS / "segoeui.ttf"))

# Palette
BG = "#0b1020"
TILE = "#111827"
TILE_EDGE = "#334155"
ORANGE = "#f97316"
AMBER = "#fbbf24"
TEAL = "#2dd4bf"
NODE = "#f8fafc"

# Logo geometry on a 128 x 128 grid: a small decision tree whose leaves are two classes.
ROOT_NODE = (64, 30, 11)
INNER = [(38, 64, 9), (90, 64, 9)]
LEAVES = [(22, 98, 8, ORANGE), (52, 98, 8, TEAL), (76, 98, 8, TEAL), (106, 98, 8, ORANGE)]
EDGES = [(ROOT_NODE, INNER[0]), (ROOT_NODE, INNER[1])] + [
    (INNER[i // 2], leaf) for i, leaf in enumerate(LEAVES)
]


def logo_svg() -> str:
    edges = "".join(
        f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}"/>' for a, b in EDGES
    )
    leaves = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>' for x, y, r, c in LEAVES)
    inner = "".join(f'<circle cx="{x}" cy="{y}" r="{r}"/>' for x, y, r in INNER)
    rx, ry, rr = ROOT_NODE
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 128" width="440" height="128" role="img" aria-label="mlkit-rs">
  <style>
    .word {{ fill: #0f172a; }}
    @media (prefers-color-scheme: dark) {{ .word {{ fill: #f1f5f9; }} }}
  </style>
  <defs>
    <linearGradient id="edge" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="{AMBER}"/><stop offset="1" stop-color="{ORANGE}"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="124" height="124" rx="28" fill="{TILE}" stroke="{TILE_EDGE}" stroke-width="2"/>
  <g stroke="url(#edge)" stroke-width="5" stroke-linecap="round">{edges}</g>
  <g fill="{AMBER}">{inner}</g>
  <circle cx="{rx}" cy="{ry}" r="{rr}" fill="{NODE}"/>
  {leaves}
  <text x="152" y="86" font-family="Segoe UI, Inter, Helvetica, Arial, sans-serif" font-size="64" font-weight="700"><tspan class="word">mlkit</tspan><tspan fill="{ORANGE}">-rs</tspan></text>
</svg>
"""


def draw_icon(img: Image.Image, ox: int, oy: int, scale: float) -> None:
    d = ImageDraw.Draw(img)
    s = lambda v: v * scale  # noqa: E731
    d.rounded_rectangle(
        [ox + s(2), oy + s(2), ox + s(126), oy + s(126)],
        radius=s(28), fill=TILE, outline=TILE_EDGE, width=max(1, round(s(2))),
    )
    for a, b in EDGES:
        d.line([ox + s(a[0]), oy + s(a[1]), ox + s(b[0]), oy + s(b[1])], fill=ORANGE, width=round(s(5)))

    def dot(x, y, r, c):
        d.ellipse([ox + s(x - r), oy + s(y - r), ox + s(x + r), oy + s(y + r)], fill=c)

    for x, y, r in INNER:
        dot(x, y, r, AMBER)
    dot(*ROOT_NODE, NODE)
    for x, y, r, c in LEAVES:
        dot(x, y, r, c)


def logo_png() -> None:
    img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    draw_icon(img, 0, 0, 4)
    img.save(HERE / "logo.png")


def social_preview() -> None:
    w, h = 1280, 640
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    draw_icon(img, 110, 190, 2.0)
    big = ImageFont.truetype(SANS_BOLD, 112)
    d.text((410, 196), "mlkit", font=big, fill="#f1f5f9")
    d.text((410 + d.textlength("mlkit", font=big), 196), "-rs", font=big, fill=ORANGE)
    sub = ImageFont.truetype(SANS, 38)
    d.text((414, 352), "Classical machine learning for tabular data,", font=sub, fill="#cbd5e1")
    d.text((414, 400), "in pure Rust.", font=sub, fill="#cbd5e1")
    small = ImageFont.truetype(MONO, 26)
    d.text((414, 490), "Pipelines · GBDT · CV & search · predict_one in µs", font=small, fill="#64748b")
    img.save(HERE / "social-preview.png", optimize=True)


# ---------------------------------------------------------------- demo GIF

W, H = 960, 560
PAD = 22
BAR = 38
LINE = 21
FONT = ImageFont.truetype(MONO, 16)
FONT_B = ImageFont.truetype(MONO_BOLD, 16)
TITLE = ImageFont.truetype(SANS, 14)

C = {
    "text": "#e2e8f0", "kw": "#c084fc", "ty": "#5eead4", "str": "#fcd34d", "num": "#fb923c",
    "com": "#64748b", "mac": "#f472b6", "fn": "#93c5fd", "prompt": "#4ade80", "dim": "#94a3b8",
}
KEYWORDS = {"use", "fn", "let", "struct", "pub", "impl", "for", "in", "mut", "as", "move", "return"}
TOKEN = re.compile(
    r"(?P<com>//.*)|(?P<str>\"[^\"]*\")|(?P<mac>#\[[^\]]*\]|\w+!)|(?P<num>\b\d[\d_.]*\b)"
    r"|(?P<word>[A-Za-z_]\w*)|(?P<other>.)"
)


def highlight(line: str):
    out = []
    for m in TOKEN.finditer(line):
        kind, text = m.lastgroup, m.group()
        if kind == "word":
            after = line[m.end():m.end() + 1]
            if text in KEYWORDS:
                kind = "kw"
            elif text[0].isupper():
                kind = "ty"
            elif after == "(":
                kind = "fn"
            else:
                kind = "text"
        elif kind == "other":
            kind = "text"
        out.append((text, C[kind]))
    return out


def window(title: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8, 8, W - 8, H - 8], radius=12, fill="#0f172a", outline="#1e293b", width=2)
    d.rounded_rectangle([8, 8, W - 8, 8 + BAR], radius=12, fill="#1e293b")
    d.rectangle([8, 8 + BAR - 12, W - 8, 8 + BAR], fill="#1e293b")
    for i, c in enumerate(["#f87171", "#fbbf24", "#4ade80"]):
        d.ellipse([26 + i * 22, 21, 38 + i * 22, 33], fill=c)
    tw = d.textlength(title, font=TITLE)
    d.text(((W - tw) / 2, 17), title, font=TITLE, fill=C["dim"])
    return img


def render(title: str, lines, cursor=None) -> Image.Image:
    """lines: list of [(text, color, bold?)] spans."""
    img = window(title)
    d = ImageDraw.Draw(img)
    y = 8 + BAR + PAD - 4
    for spans in lines:
        x = PAD + 8
        for span in spans:
            text, color = span[0], span[1]
            font = FONT_B if len(span) > 2 and span[2] else FONT
            d.text((x, y), text, font=font, fill=color)
            x += d.textlength(text, font=font)
        y += LINE
    if cursor is not None:
        cx, cy = cursor
        d.rectangle([cx, cy, cx + 9, cy + 18], fill=C["text"])
    return img


def demo_gif() -> None:
    src = (ROOT / "crates/mlkit/examples/model_selection_tour.rs").read_text(encoding="utf-8").splitlines()
    # Exact excerpts of the example: the typed search space and the halving search.
    excerpt = src[5:19] + ["    // ..."] + src[33:40]
    frames, durations = [], []

    def push(img, ms):
        frames.append(img)
        durations.append(ms)

    title_code = "crates/mlkit/examples/model_selection_tour.rs"
    shown = []
    for i, line in enumerate(excerpt):
        shown.append(highlight(line))
        push(render(title_code, shown), 90 if line.strip() else 40)
    push(render(title_code, shown), 2600)

    prompt = [("~/mlkit-rs", C["fn"], True), (" $ ", C["prompt"], True)]
    term = "Terminal"
    session = []

    def run(cmd: str, output, compile_line: str):
        nonlocal session
        base = list(session)
        for k in range(0, len(cmd) + 1, 2):
            typed = prompt + [(cmd[:k], C["text"])]
            img = render(term, base + [typed])
            push(img, 45)
        session = base + [prompt + [(cmd, C["text"])]]
        push(render(term, session), 350)
        session.append([("    Finished ", C["prompt"], True), (compile_line, C["text"])])
        session.append([("     Running ", C["prompt"], True), (f"`target/release/examples/{cmd.split()[-1]}`", C["text"])])
        push(render(term, session), 500)
        for line in output:
            session.append([(line, C["text"])])
            push(render(term, session), 260)
        session.append([])
        push(render(term, session), 1800)

    run(
        "cargo run --release --example model_selection_tour",
        [
            "halving round: 27 candidates on  50 rows/fold, best R2 = 0.4766",
            "halving round:  9 candidates on 150 rows/fold, best R2 = 0.9547",
            "halving round:  3 candidates on 450 rows/fold, best R2 = 0.9859",
            "best params: Params { learning_rate: 0.256618484238417, max_leaf_nodes: 6, l2_regularization: 1.0 }"[:86] + "…",
            "nested CV R2 = 0.9868 ± 0.0048",
            "RFECV kept 3 features: [0, 1, 2]",
            "permutation importance: [0.771, 0.626, 0.326, 0.003, 0.002, 0.001]",
        ],
        "`release` profile [optimized] target(s)",
    )
    run(
        "cargo run --release --example tabular_pipeline",
        [
            "Loaded table: 16 rows x 4 features",
            "Best C = 0.1, 4-fold CV Accuracy = 100.00%",
            "Serialized versioned artifact size: 1191 bytes",
            "Online predict_one result for incoming record: approved=1",
        ],
        "`release` profile [optimized] target(s)",
    )
    durations[-1] = 3500

    # One shared palette built from the final frames of both scenes keeps colors stable.
    ref = Image.new("RGB", (W, H * 2 + 40))
    ref.paste(frames[len(excerpt)], (0, 0))
    ref.paste(frames[-1], (0, H))
    swatch = ImageDraw.Draw(ref)  # every theme color gets a palette slot, however small
    theme = list(C.values()) + ["#f87171", "#fbbf24", "#4ade80", "#1e293b", "#0f172a", BG]
    for i, c in enumerate(theme):
        swatch.rectangle([i * 40, H * 2, i * 40 + 39, H * 2 + 39], fill=c)
    ref = ref.quantize(colors=128)
    pal = [f.quantize(palette=ref, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(
        HERE / "demo.gif", save_all=True, append_images=pal[1:], duration=durations,
        loop=0, optimize=True, disposal=1,
    )


if __name__ == "__main__":
    (HERE / "logo.svg").write_text(logo_svg(), encoding="utf-8", newline="\n")
    logo_png()
    social_preview()
    demo_gif()
    for name in ["logo.svg", "logo.png", "social-preview.png", "demo.gif"]:
        print(f"{name}: {(HERE / name).stat().st_size // 1024} KiB")

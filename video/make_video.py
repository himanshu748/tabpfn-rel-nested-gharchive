"""Render the short NestedRel walkthrough video with edge-tts narration."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import edge_tts
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parents[1]
OUT = ROOT / "video" / "build"
W, H = 1280, 720
BG = "#090A14"
PANEL = "#151832"
PURPLE = "#8A82CC"
TEAL = "#7DE8D8"
WHITE = "#F5F3FF"
MUTED = "#C7C2F5"
GREEN = "#8BEE78"

SLIDES = [
    {
        "title": "NestedRel for TabPFN-Rel",
        "bullets": [
            "Teaching relational prediction to read nested event payloads",
            "Dictionaries become curated scalar columns",
            "Nested lists become linked child and grandchild tables",
            "Fixed lexical hashes expose text without learning future vocabulary",
            "Benchmark: 884k public GitHub events from GH Archive",
        ],
        "narration": "This walkthrough introduces NestedRel, a small improvement layer for TabPFN Rel. It teaches relational prediction to consume the dictionaries, lists, and sequences that real event payloads contain, including recursively nested lists, then proves the approach on eight hundred eighty-four thousand public GitHub events from GH Archive.",
    },
    {
        "title": "The problem: payload is not flat",
        "bullets": [
            'PushEvent payload: size, ref, commits[]',
            'Issues and pull requests hide useful state inside objects',
            'Manual flattening is brittle and easy to leak',
            'TabPFN-Rel needs ordinary linked tables',
        ],
        "narration": "GH Archive events arrive as newline-delimited JSON. A push has a list of commits. Issues and pull requests hide useful state inside nested objects. Hand flattening this structure is brittle, and it is easy to accidentally leak future information. TabPFN Rel instead expects ordinary tables with explicit foreign keys and timestamps.",
    },
    {
        "title": "The transformation",
        "bullets": [
            "relationalize_records(): nested JSON to linked tables",
            "flatten_nested(): recursive scalar leaves, stable names",
            "explode_list_column(): arrays become child rows",
            "Parent key, cutoff timestamp, and item position are preserved",
            "relational_schema() emits database.yaml entries directly",
        ],
        "narration": "NestedRel converts nested records into linked tables recursively. Scalar dictionary leaves keep stable parent-child names. Lists become child rows, and nested lists become grandchild rows with surrogate keys. Fixed lexical statistics and token hash buckets expose message and label text without learning a vocabulary from the future. relational schema then emits the database yaml entries directly.",
    },
    {
        "title": "A real relational benchmark",
        "bullets": [
            "884,273 raw events; complete histories for a 10% repository slice",
            "70,001 events across 21,120 repositories",
            "59,927 commit rows exploded from payload.commits[]",
            "Plus issue labels, pull-request labels, and requested reviewers",
        ],
        "narration": "The benchmark reads more than eight hundred eighty-four thousand raw events from six hours of GH Archive. It selects a deterministic ten percent repository slice, but keeps every event for those repositories, so labels remain exact. The prepared database has seventy thousand events, twenty-one thousand repositories, nearly sixty thousand commit rows, and child tables for labels and requested reviewers.",
    },
    {
        "title": "Prediction task and leakage control",
        "bullets": [
            "Entity: repository",
            "Population: any event in the previous 30 minutes",
            "Label: at least one PushEvent in the next 30 minutes",
            "Child rows copy the parent timestamp; database freezes at test cutoff",
        ],
        "narration": "The task is repository pulse forecasting. If a repository had any event in the previous thirty minutes, will it receive at least one push in the next thirty minutes? Population selection only uses the backward window. Labels only use the forward window. Generated child rows copy the parent event timestamp, and the database is frozen at the test cutoff.",
    },
    {
        "title": "Held-out results",
        "image": "docs/assets/results.png",
        "bullets": [
            "Hand-engineered LightGBM baseline: 0.7516 AP / 0.8642 AUC",
            "TabPFN-Rel + NestedRel: 0.7873 AP / 0.8828 AUC",
            "+0.0357 average precision over the strong GBDT baseline",
        ],
        "narration": "On two thousand two hundred twenty-three held-out repositories, a hand-engineered LightGBM baseline using eighty leakage-safe event-window features reaches zero point seven five one six average precision. TabPFN Rel with NestedRel reaches zero point seven eight seven three. ROC AUC improves from zero point eight six four two to zero point eight eight two eight.",
    },
    {
        "title": "What the ablation says",
        "bullets": [
            "Events-only TabPFN-Rel: 0.7766 AP / 0.8766 AUC",
            "NestedRel representation: 0.7873 AP / 0.8828 AUC",
            "+0.0107 AP / +0.0062 AUC over the events-only ablation",
            "The larger win is relational event context",
        ],
        "narration": "The ablation is reported honestly. Events-only TabPFN Rel already performs well because pushes are bursty. NestedRel adds zero point zero one zero seven average precision and zero point zero zero six two ROC AUC. The events-only variant is slightly better on F one at a fixed threshold, so the project reports ranking metrics and threshold metrics separately. The mechanism is general and matters most when payload content carries the signal.",
    },
    {
        "title": "Reproducible and reusable",
        "bullets": [
            "Apache-2.0 public repository",
            "Unit tests, lint, CI, exact raw-file checksums, strong GBDT baseline",
            "One command prepares the relational database",
            "Same pattern fits clickstreams, payments, logs, and warehouse JSON",
        ],
        "narration": "The project is Apache two licensed and reproducible. It includes unit tests, lint, continuous integration, exact source-file checksums, temporal task definitions, a hand-engineered GBDT baseline, and ablation scripts. The same nested-to-relational pattern fits clickstreams, payment events, application logs, and warehouse JSON columns.",
    },
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(path, size)


def wrapped(draw: ImageDraw.ImageDraw, text: str, width: int, fnt) -> list[str]:
    words = text.split()
    lines: list[str] = []
    line = ""
    for word in words:
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= width:
            line = trial
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def render_slide(index: int, spec: dict) -> Path:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((54, 48, W - 54, H - 48), radius=28, fill=PANEL, outline="#252A66", width=3)
    draw.text((92, 82), "NestedRel  •  Advent of TabPFN-4", font=font(24), fill=TEAL)
    draw.text((92, 132), spec["title"], font=font(48, True), fill=WHITE)
    y = 230
    if spec.get("image"):
        chart = Image.open(ROOT / spec["image"]).convert("RGB")
        chart.thumbnail((610, 330))
        im.paste(chart, (620, 220))
    max_width = 500 if spec.get("image") else 1060
    for bullet in spec["bullets"]:
        draw.ellipse((96, y + 10, 110, y + 24), fill=GREEN)
        lines = wrapped(draw, bullet, max_width, font(29))
        for line in lines:
            draw.text((130, y), line, font=font(29), fill=MUTED)
            y += 42
        y += 17
    draw.text((92, H - 92), f"{index + 1} / {len(SLIDES)}", font=font(20), fill=PURPLE)
    path = OUT / f"slide-{index}.png"
    im.save(path)
    return path


async def render_audio(index: int, spec: dict) -> Path:
    path = OUT / f"voice-{index}.mp3"
    communicate = edge_tts.Communicate(spec["narration"], "en-US-AriaNeural", rate="+12%")
    await communicate.save(str(path))
    return path


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    slide_paths = [render_slide(i, spec) for i, spec in enumerate(SLIDES)]
    async def all_audio():
        return await asyncio.gather(*(render_audio(i, spec) for i, spec in enumerate(SLIDES)))

    audio_paths = asyncio.run(all_audio())
    segments = []
    for i, (slide, audio) in enumerate(zip(slide_paths, audio_paths, strict=True)):
        segment = OUT / f"segment-{i}.mp4"
        run([
            "ffmpeg", "-y", "-loop", "1", "-i", str(slide), "-i", str(audio),
            "-c:v", "libx264", "-preset", "medium", "-tune", "stillimage",
            "-c:a", "aac", "-b:a", "128k", "-pix_fmt", "yuv420p",
            "-shortest", str(segment),
        ])
        segments.append(segment)
    concat = OUT / "concat.txt"
    concat.write_text("".join(f"file '{p}'\n" for p in segments))
    final = ROOT / "video" / "nestedrel-walkthrough.mp4"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", str(final)])
    print(final)


if __name__ == "__main__":
    main()

"""Match local camera clips to CSV frames and render a review sheet for each group."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from representations import SOURCE

VIDEO_ROOT = Path(os.environ.get("ROBOT_VIDEO_ROOT", SOURCE / "data")).expanduser().resolve()
WORK = Path(__file__).resolve().parent / "video_review_output"
FONT = ImageFont.load_default(size=13)
CROPS = {"real": (460, 220, 80, 125), "sim": (500, 172, 88, 188)}


def extract(path, frame_indices, width=160, crop=None):
    unique = sorted(set(frame_indices))
    selection = "+".join(f"eq(n\\,{index})" for index in unique)
    if crop:
        w, h, x, y = crop
        filters = f"select={selection},crop={w}:{h}:{x}:{y},scale={width}:-2"
        height = 2 * round(h * width / w / 2)
    else:
        filters = f"select={selection},scale={width}:-2"
        height = 2 * round(360 * width / 640 / 2)
    result = subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", str(path),
                             "-filter_threads", "1", "-vf", filters, "-fps_mode", "passthrough",
                             "-c:v", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo", "-"],
                            capture_output=True, check=True)
    pixels = width * height * 3
    if len(result.stdout) != pixels * len(unique):
        raise ValueError(f"Missing frames for {path}: {len(result.stdout) // pixels}/{len(unique)}")
    frames = {index: Image.frombytes("RGB", (width, height), result.stdout[i*pixels:(i+1)*pixels])
              for i, index in enumerate(unique)}
    return [frames[index] for index in frame_indices]


def episode(pre, row):
    video = VIDEO_ROOT / row.domain / "video"
    if row.domain == "sim":
        video /= row.label
    video /= Path(row.source).with_suffix(".mp4")
    clip = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                           "-show_entries", "stream=nb_frames,r_frame_rate,duration", "-of", "json", str(video)],
                          capture_output=True, check=True)
    stream = json.loads(clip.stdout)["streams"][0]
    frame = pre.read_episode(pre.episode_path(row), row.domain)
    t = frame.timestamp.to_numpy() - frame.timestamp.iloc[0]
    if int(stream["nb_frames"]) != len(t):
        raise ValueError(f"CSV and video frame counts differ for {row.episode_key}: {len(t)} vs {stream['nb_frames']}")
    grip = frame[pre.GROUPS[row.active_side]["hand"]].to_numpy().mean(axis=1)
    g, r, _ = pre.grip_boundaries(grip)
    return video, t, g, r, stream


def review(pre, row, width, crop, uniform, center, radius, step):
    path, t, grasp, release, stream = episode(pre, row)
    g, r = t[[grasp, release]]
    requested = (np.linspace(0., t[-1], uniform) if uniform else
                 [0., g - .6, g + .10, g + (r-g)*.35, g + (r-g)*.75, r, r + .4, r + 1.2, t[-1]])
    if center is None:
        indices = [int(np.argmin(np.abs(t-s))) for s in requested]
    else:
        indices = list(np.clip(np.arange(center - radius, center + radius + 1, step), 0, len(t)-1))
    frames = extract(path, indices, width, crop)
    return row, path, t, grasp, release, stream, indices, frames


def render(group, path):
    width, height = group[0][-1][0].size
    padding = 3
    cell_width, cell_height = width + 2 * padding, height + 24
    columns = min(9, len(group[0][-1]))
    strips = (len(group[0][-1]) + columns - 1) // columns
    row_height = strips * cell_height + 23
    sheet = Image.new("RGB", (columns * cell_width, len(group) * row_height), "#eff2f5")
    draw = ImageDraw.Draw(sheet)
    for i, (row, _, t, grasp, release, _, indices, frames) in enumerate(group):
        y = i * row_height
        title = f"{row.episode_key}  {row.split} / {row.label}    CSV: grasp f{grasp} {t[grasp]:.2f}s, release f{release} {t[release]:.2f}s"
        draw.text((6, y+3), title, fill="#111820", font=FONT)
        for j, (index, frame) in enumerate(zip(indices, frames)):
            x = (j % columns) * cell_width + padding
            top = y + (j // columns) * cell_height
            sheet.paste(frame, (x, top+23))
            draw.text((x, top+25+height), f"f{index} / {t[index]:.2f}s", fill="#222834", font=FONT)
    sheet.save(path, quality=88)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--keys", nargs="*")
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--uniform", type=int, default=0)
    parser.add_argument("--domain", choices=("real", "sim"))
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--radius", type=int, default=12)
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--per-page", type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, str(SOURCE))
    import preprocess as pre

    data = SOURCE / "results/preprocessing"
    cases = pd.concat([pd.read_csv(data / "features.csv").copy().assign(split="development"),
                       pd.read_csv(data / "test_features.csv").copy().assign(split="reference")], ignore_index=True)
    if args.keys:
        cases = cases[cases.episode_key.isin(args.keys)]
    if args.domain:
        cases = cases[cases.domain.eq(args.domain)]
    anchors = pd.read_csv(args.anchors).set_index("episode_key").center.to_dict() if args.anchors else {}
    if args.anchors:
        cases = cases[cases.episode_key.isin(anchors)]
    cases = cases.sort_values(["split", "domain", "label", "episode_index"])
    WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (split, domain, label), group in cases.groupby(["split", "domain", "label"], sort=False):
            for begin in range(0, len(group), args.per_page):
                page = group.iloc[begin:begin+args.per_page]
                frames = list(pool.map(lambda row: review(pre, row, args.width, CROPS[domain] if args.crop else None,
                                                         args.uniform, anchors.get(row.episode_key), args.radius, args.step),
                                       [row for _, row in page.iterrows()]))
                prefix = "detail" if args.anchors else "sample" if args.keys else "phase"
                path = WORK / f"{prefix}_{split}_{domain}_{label}_{begin // args.per_page + 1:02}.jpg"
                render(frames, path)
                for row, clip, t, g, r, stream, _, _ in frames:
                    rows.append(dict(episode_key=row.episode_key, split=split, label=label, video=str(clip),
                                     frame_count=len(t), video_fps=stream["r_frame_rate"],
                                     video_duration=float(stream["duration"]), csv_duration=t[-1],
                                     csv_grasp_frame=g, csv_release_frame=r, sheet=path.name))
    match_name = ("detail_matches.csv" if args.anchors else "sample_matches.csv" if args.keys
                  else f"video_csv_alignment_{args.domain or 'all'}.csv")
    pd.DataFrame(rows).to_csv(WORK / match_name, index=False)


if __name__ == "__main__":
    main()

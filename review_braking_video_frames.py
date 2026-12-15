"""Extract timed frame sequences from the common-test videos for visual review."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from preprocess import (
    CLUSTERING_RESULTS, DOMAIN, ID, KEY, LABEL, PREPROCESSING_RESULTS, RELEASE, episode_path, read_episode,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tmp" / "ward_braking_video_review"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT = ImageFont.truetype("arial.ttf", 17)
OFFSETS = [-.65, -.4, -.2, 0., .12, .24, .36, .48, .60, .75, .95, 1.20, 1.55, 2.0, 2.5]


def video_frames(video, path, indices, crop):
    expr = "+".join(f"eq(n\\,{index})" for index in indices)
    width, height = 440, 246
    filters = f"select={expr},crop={crop},scale={width}:{height}:force_original_aspect_ratio=decrease,"
    filters += f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black"
    result = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", str(video),
                             "-vf", filters, "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-c:v", "rawvideo",
                             "-threads", "1", "-f", "rawvideo", "pipe:1"], capture_output=True, check=True)
    pixels = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, height, width, 3)
    assert len(pixels) == len(indices), (video, len(pixels), len(indices))
    columns = 4
    row_height = height + 26
    sheet = Image.new("RGB", (columns * width, ((len(indices) + columns - 1) // columns) * row_height), "white")
    draw = ImageDraw.Draw(sheet)
    for position, (array, (index, label)) in enumerate(zip(pixels, indices.items(), strict=True)):
        x, y = position % columns * width, position // columns * row_height
        draw.text((x + 8, y + 4), f"{path.name} | f{index} | {label}", fill="black", font=FONT)
        sheet.paste(Image.fromarray(array), (x, y + 26))
    sheet.save(path.with_suffix(".jpg"), quality=92)


def review(row):
    domain, key, label, index = (row[name] for name in (DOMAIN, KEY, LABEL, ID))
    video = ROOT / "project" / "data" / domain / "video"
    if domain == "sim":
        video /= label
    video /= f"episode_{index:06}.mp4"
    frames = read_episode(episode_path(row), domain)
    time = frames.timestamp.to_numpy() - frames.timestamp.iloc[0]
    count, duration = imageio_ffmpeg.count_frames_and_secs(str(video))
    reader = imageio_ffmpeg.read_frames(str(video))
    metadata = next(reader)
    reader.close()
    release = time[row[RELEASE]]
    anchor = row["placement_time"]
    assert abs(count - len(time)) <= 1 and abs(duration - time[-1]) < .3, (video, count, len(time), duration, time[-1])
    indices = {int(np.abs(time - (anchor + offset)).argmin()): None for offset in OFFSETS}
    indices.update({row[RELEASE]: None, count - 1: None})
    indices = {i: f"{time[i]:.2f}s  ({time[i] - anchor:+.2f}s)" for i in sorted(indices) if i < count}
    crop = "iw*0.62:ih*0.72:iw*0.18:ih*0.20" if domain == "real" else "iw*0.69:ih*0.62:iw*0.10:ih*0.38"
    video_frames(video, OUTPUT / key.replace(":", "_"), indices, crop)
    return {KEY: key, "release_window_center_s": anchor, "threshold_release_s": release, "distance": row["distance"],
            "video_frames": count, "csv_frames": len(time), "video_fps": metadata["fps"],
            "frames_reviewed": " ".join(map(str, indices))}


def main():
    OUTPUT.mkdir(exist_ok=True)
    assignments = pd.read_csv(CLUSTERING_RESULTS / "motion_search" / "video_review" / "ward_video_observations.csv")
    test = pd.read_csv(PREPROCESSING_RESULTS / "test_features.csv")
    data = test.merge(assignments, on=[KEY, LABEL, DOMAIN], validate="one_to_one")
    data = data.sort_values([DOMAIN, "cluster", "distance"])
    assert len(data) == 19
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(review, data.to_dict("records")))
    pd.DataFrame(rows).to_csv(OUTPUT / "frame_index.csv", index=False)


if __name__ == "__main__":
    main()

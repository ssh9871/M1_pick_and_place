"""Review settled postures using full camera context and color-object close-ups."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import find_objects, label

from benchmark import OUT
from video_phase_review import WORK, extract

FONT = ImageFont.load_default(size=15)


def color_component(frame, green):
    rgb = np.array(frame, dtype=float)
    r, g, b = np.moveaxis(rgb, -1, 0)
    region = (g > 1.22 * r) & (g > 1.18 * b) & (g > 32) if green else (
        (r > 1.38 * g) & (r > 1.55 * b) & (r > 45))
    region[:165] = False
    conn, n = label(region)
    if not n:
        return None
    areas = np.bincount(conn.ravel())[1:]
    component = areas.argmax() + 1
    box = find_objects(conn)[component - 1]
    return box if areas[component - 1] >= 35 else None


def closeup(frame, green):
    box = color_component(frame, green)
    if box is None:
        return frame.crop((200, 236, 436, 360)).resize((220, 128)), "object indistinct"
    y, x = box
    cx = (x.start + x.stop) // 2
    cy = (y.start + y.stop) // 2
    bottom = min(360, cy + 27)
    crop = frame.crop((cx - 43, bottom - 54, cx + 43, bottom)).resize((220, 128))
    flag = "at image edge" if y.stop >= 359 or x.start == 0 or x.stop >= 640 else ""
    return crop, flag


def main():
    fail = pd.read_csv(OUT / "video_failure_notes.csv")
    success = pd.read_csv(OUT / "video_success_windows.csv")
    tagged = pd.concat([fail, success]).set_index("episode_key")
    for domain, fps in (("real", 30.), ("sim", 9.38)):
        refs = pd.read_csv(WORK / f"video_csv_alignment_{domain}.csv")
        refs = refs.assign(number=refs.episode_key.str.split(":").str[1].astype(int)).sort_values("number")
        for i in range(0, len(refs), 6):
            page = refs.iloc[i:i+6]
            sheet = Image.new("RGB", (6 * 225, 160 * len(page)), "#eff2f6")
            draw = ImageDraw.Draw(sheet)
            for j, row in enumerate(page.itertuples()):
                top = 160*j
                released = int(tagged.loc[row.episode_key, "first_separated_frame"])
                indices = [0] + [min(row.frame_count - 1, released + round(fps * sec)) for sec in (.25, .70, 1.25, 1.9)] + [row.frame_count-1]
                frames = extract(Path(row.video), indices, 640)
                draw.text((4, top+2), row.episode_key, fill="#151922", font=FONT)
                for k, (frame, index) in enumerate(zip(frames, indices)):
                    if domain == "sim" and k:
                        pic, flag = closeup(frame, row.number >= 25)
                    else:
                        pic, flag = frame.crop((130, 120 if domain == 'real' else 200, 510, 353)).resize((220, 128)), ""
                    sheet.paste(pic, (225*k, top+20))
                    draw.text((225*k+4, top+147), f"f{index} {flag}", fill="#151922", font=FONT)
            sheet.save(WORK / f"posture_{domain}_{i//6+1:02}.jpg", quality=92)


if __name__ == "__main__":
    main()

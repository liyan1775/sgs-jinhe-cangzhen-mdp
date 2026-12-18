# -*- coding: utf-8 -*-
"""
成片音画质检（ffprobe）+ 抽取覆盖6大幕的8张关键帧 + 验证 GitHub Pages 在线地址。
"""

import json
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUTPUT = ROOT / "output"
KEYDIR = OUTPUT / "keyframes"


def main():
    mp4 = OUTPUT / "final_bilibili.mp4"
    assert mp4.is_file(), f"成片不存在: {mp4}"

    probe_raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(mp4)
    ], text=True)
    info = json.loads(probe_raw)
    v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
    v_dur = float(v_stream.get("duration", info["format"]["duration"]))
    a_dur = float(a_stream.get("duration", info["format"]["duration"]))

    print(f"[VIDEO] {v_stream['width']}x{v_stream['height']}, fps={v_stream['r_frame_rate']}, codec={v_stream['codec_name']}, dur={v_dur:.2f}s")
    print(f"[AUDIO] {a_stream['sample_rate']}Hz, ch={a_stream['channels']}, codec={a_stream['codec_name']}, dur={a_dur:.2f}s")
    assert v_stream["width"] == 1920 and v_stream["height"] == 1080
    assert abs(v_dur - a_dur) < 0.35, f"音画时长差过大: {abs(v_dur - a_dur)}"

    tl = json.loads((BUILD / "timeline.json").read_text("utf-8"))
    KEYDIR.mkdir(parents=True, exist_ok=True)

    # 每幕抽1~2张关键帧（覆盖全部6幕）
    samples = []
    for i, sc in enumerate(tl["scenes"]):
        mid = sc["start"] + 0.55 * (sc["end"] - sc["start"])
        samples.append((f"{i+1:02d}_{sc['id']}_mid.png", mid))
        if sc["id"] in ("S2_CHEATSHEET", "S4_MDP_RESET"):
            late = sc["start"] + 0.85 * (sc["end"] - sc["start"])
            samples.append((f"{i+1:02d}_{sc['id']}_late.png", late))

    for fname, t in samples:
        out_png = KEYDIR / fname
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(mp4), "-frames:v", "1", str(out_png)
        ], check=True)
    print(f"[KEYFRAMES] 已抽取 {len(samples)} 张关键帧至 {KEYDIR}")

    # 校验 GitHub Pages 在线状态
    pages_url = "https://liyan1775.github.io/sgs-jinhe-cangzhen-mdp/"
    try:
        req = urllib.request.Request(pages_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
            print(f"[PAGES] HTTP {resp.status} OK, title match={'锦盒藏珍' in body}")
    except Exception as e:
        print(f"[PAGES] 尚未就绪或检查异常: {e}")


if __name__ == "__main__":
    main()

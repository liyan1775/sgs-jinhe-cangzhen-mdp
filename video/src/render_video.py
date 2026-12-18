# -*- coding: utf-8 -*-
"""
4 进程并行 Playwright 1920x1080@30fps 渲染 + FFmpeg 无损封装成片与爆款封面。
"""

import concurrent.futures
import json
import math
import os
import sys
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUTPUT = ROOT / "output"
TEMPLATES = ROOT / "templates"
FPS = 30
WORKERS = 4


def browser_executable() -> str:
    choices = [
        os.getenv("RENDER_BROWSER"),
        Path(os.environ.get("ProgramFiles", "")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe",
    ]
    for c in choices:
        if c and Path(c).is_file():
            return str(c)
    raise FileNotFoundError("未找到 Chrome 或 Edge 浏览器可执行文件")


def render_cover(browser_path: str):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD, prefix="cover-") as tmp:
        env = {**os.environ, "TEMP": tmp, "TMP": tmp, "TMPDIR": tmp}
        with sync_playwright() as api:
            ctx = api.chromium.launch_persistent_context(
                str(Path(tmp) / "profile"),
                executable_path=browser_path,
                headless=True,
                args=["--disable-crash-reporter", "--disable-breakpad", "--disable-background-networking"],
                env=env,
                viewport={"width": 1920, "height": 1080},
                device_scale_factor=1,
            )
            try:
                page = ctx.pages[0]
                page.goto((TEMPLATES / "cover.html").as_uri(), wait_until="load")
                page.evaluate("() => document.fonts.ready")
                page.screenshot(path=str(OUTPUT / "cover_final.png"))
            finally:
                ctx.close()
    print(f"[COVER] Saved {OUTPUT / 'cover_final.png'}")


def render_segment(args):
    seg_idx, start_frame, end_frame, timeline_json, browser_path = args
    seg_out = BUILD / f"seg_{seg_idx}.mp4"
    with tempfile.TemporaryDirectory(dir=BUILD, prefix=f"seg{seg_idx}-") as tmp:
        env = {**os.environ, "TEMP": tmp, "TMP": tmp, "TMPDIR": tmp}
        with sync_playwright() as api:
            ctx = api.chromium.launch_persistent_context(
                str(Path(tmp) / "profile"),
                executable_path=browser_path,
                headless=True,
                args=["--disable-crash-reporter", "--disable-breakpad", "--disable-background-networking"],
                env=env,
                viewport={"width": 1920, "height": 1080},
                device_scale_factor=1,
            )
            try:
                page = ctx.pages[0]
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.add_init_script("window.TIMELINE = " + timeline_json)
                page.goto((TEMPLATES / "scene.html").as_uri(), wait_until="load")
                page.evaluate("() => document.fonts.ready")

                cmd = [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "pipe:0",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "17",
                    str(seg_out),
                ]
                with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
                    try:
                        for f_idx in range(start_frame, end_frame):
                            page.evaluate("(t) => window.setTime(t)", f_idx / FPS)
                            enc.stdin.write(page.screenshot(type="jpeg", quality=95))
                        enc.stdin.close()
                        if enc.wait() != 0:
                            raise RuntimeError(f"FFmpeg segment {seg_idx} failed")
                    finally:
                        if enc.poll() is None:
                            enc.kill()
                if errors:
                    raise RuntimeError(f"JS errors in seg {seg_idx}: {errors}")
            finally:
                ctx.close()
    return seg_idx, end_frame - start_frame, str(seg_out)


def render_preview(browser_path: str, tl: dict, tl_text: str):
    """快速渲染封面 + 7幕中段帧 + S2B第5拍收尾帧（约10秒）供美术总监终审。"""
    keydir = OUTPUT / "keyframes"
    keydir.mkdir(parents=True, exist_ok=True)
    render_cover(browser_path)

    samples = []
    for i, sc in enumerate(tl["scenes"]):
        mid = sc["start"] + 0.58 * (sc["end"] - sc["start"])
        samples.append((f"{i+1:02d}_{sc['id']}_mid.png", mid))
        if sc["id"] == "S2B_RULES_EXPLAIN":
            end_shot = sc["start"] + 0.90 * (sc["end"] - sc["start"])
            samples.append((f"{i+1:02d}_{sc['id']}_end5.png", end_shot))
        elif sc["id"] == "S1_HOOK":
            samples.append((f"{i+1:02d}_{sc['id']}_p1.png", sc["start"] + 0.30 * (sc["end"] - sc["start"])))
            p2 = sc["start"] + 0.78 * (sc["end"] - sc["start"])
            samples.append((f"{i+1:02d}_{sc['id']}_myth.png", p2))
        elif sc["id"] == "S5_VERIFY_ROI":
            samples.append((f"{i+1:02d}_{sc['id']}_p1.png", sc["start"] + 0.24 * (sc["end"] - sc["start"])))
            samples.append((f"{i+1:02d}_{sc['id']}_p2.png", sc["start"] + 0.64 * (sc["end"] - sc["start"])))
            samples.append((f"{i+1:02d}_{sc['id']}_p3.png", sc["start"] + 0.90 * (sc["end"] - sc["start"])))

    with tempfile.TemporaryDirectory(dir=BUILD, prefix="prev-") as tmp:
        env = {**os.environ, "TEMP": tmp, "TMP": tmp, "TMPDIR": tmp}
        with sync_playwright() as api:
            ctx = api.chromium.launch_persistent_context(
                str(Path(tmp) / "profile"),
                executable_path=browser_path,
                headless=True,
                args=["--disable-crash-reporter", "--disable-breakpad", "--disable-background-networking"],
                env=env,
                viewport={"width": 1920, "height": 1080},
                device_scale_factor=1,
            )
            try:
                page = ctx.pages[0]
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.add_init_script("window.TIMELINE = " + tl_text)
                page.goto((TEMPLATES / "scene.html").as_uri(), wait_until="load")
                page.evaluate("() => document.fonts.ready")
                for fname, t in samples:
                    page.evaluate("(t) => window.setTime(t)", t)
                    page.screenshot(path=str(keydir / fname))
                assert not errors, f"JS errors in preview: {errors}"
            finally:
                ctx.close()
    print(f"[PREVIEW] 已生成 {len(samples)} 张样帧至 {keydir}")


def main():
    t0 = time.perf_counter()
    tl_text = (BUILD / "timeline.json").read_text("utf-8")
    tl = json.loads(tl_text)
    total_frames = math.ceil(tl["duration"] * FPS)
    browser_path = browser_executable()

    if "--preview" in sys.argv:
        render_preview(browser_path, tl, tl_text)
        return

    print(f">>> 1. 渲染 1920x1080 B站封面 ({browser_path})...", flush=True)
    render_cover(browser_path)

    print(f">>> 2. 启动 {WORKERS} 进程并行渲染总计 {total_frames} 帧 ({tl['duration']:.2f}s @ {FPS}fps)...", flush=True)
    chunk = math.ceil(total_frames / WORKERS)
    tasks = []
    for i in range(WORKERS):
        s = i * chunk
        e = min(total_frames, (i + 1) * chunk)
        if s < e:
            tasks.append((i, s, e, tl_text, browser_path))

    seg_paths = [None] * len(tasks)
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for seg_idx, cnt, path in ex.map(render_segment, tasks):
            seg_paths[seg_idx] = path
            print(f"    分段 {seg_idx} 完成 ({cnt} 帧)", flush=True)

    concat_txt = BUILD / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{Path(p).as_posix()}'" for p in seg_paths), encoding="utf-8")

    final_mp4 = OUTPUT / "final_bilibili.mp4"
    print(f">>> 3. 无损拼接视频并封装混音至 {final_mp4}...", flush=True)
    subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-i", str(BUILD / "mix.wav"),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        str(final_mp4),
    ], check=True)

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[DONE] 全片渲染与封装完成！耗时 {elapsed}s -> {final_mp4}")


if __name__ == "__main__":
    main()

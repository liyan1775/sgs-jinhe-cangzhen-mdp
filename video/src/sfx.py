# -*- coding: utf-8 -*-
"""
纯 NumPy 合成克制极客氛围底垫音 + 关键节点/切幕提示音，与 voice.wav 混音输出 mix.wav。
"""

import json
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def synth_chime(n: int, sr: int, freq: float, kind: str = "ping") -> np.ndarray:
    x = np.arange(n, dtype=np.float64) / sr
    tau = 2.0 * np.pi
    if kind == "whoosh":
        # 低沉转场过渡脉冲
        f = 130.0 * np.exp(-x * 4.5) + 65.0
        tone = np.sin(tau * np.cumsum(f) / sr) * np.exp(-x * 7.5)
    elif kind == "boom":
        tone = np.sin(tau * (90.0 * x + 1.5 * (1.0 - np.exp(-x * 40.0)))) * np.exp(-x * 16.0)
    else:
        tone = (
            0.65 * np.sin(tau * freq * x) * np.exp(-x * 6.0)
            + 0.25 * np.sin(tau * freq * 2.0 * x) * np.exp(-x * 9.0)
            + 0.10 * np.sin(tau * freq * 3.0 * x) * np.exp(-x * 12.0)
        )
    env = np.minimum(1.0, x / 0.004) * np.minimum(1.0, (n / sr - x) / 0.02)
    return tone * env


def mix():
    tl = json.loads((BUILD / "timeline.json").read_text("utf-8"))
    sr = int(tl["sample_rate"])
    with wave.open(str(BUILD / "voice.wav"), "rb") as w:
        voice = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0

    count = len(voice)
    t = np.arange(count, dtype=np.float64) / sr
    tau = 2.0 * np.pi

    # 极其克制的科技感脉冲氛围底音（D小调五声音阶长音垫底，音量极低避免吵耳）
    bed = (
        0.012 * np.sin(tau * 110.0 * t)
        + 0.007 * np.sin(tau * 164.81 * t)
        + 0.004 * np.sin(tau * 220.0 * t)
    ) * (0.78 + 0.22 * np.sin(tau * t / 9.0))
    # 首尾平滑淡入淡出
    bed *= np.minimum(1.0, t / 0.8) * np.clip((count / sr - t) / 0.8, 0.0, 1.0)

    def add_sfx(start_sec: float, dur_sec: float, freq: float, kind: str, gain: float):
        i = round(start_sec * sr)
        n = min(round(dur_sec * sr), count - i)
        if i >= 0 and n > 0:
            bed[i : i + n] += gain * synth_chime(n, sr, freq, kind)

    # 在每幕开头加柔和切幕提示音
    for idx, sc in enumerate(tl["scenes"]):
        if idx == 0:
            add_sfx(0.05, 0.45, 95.0, "boom", 0.09)
        else:
            add_sfx(sc["start"], 0.35, 140.0, "whoosh", 0.055)

    # 在关键数学揭示句加清脆高亮音（对应v1.1 40句版关键句ID）
    key_line_ids = {2, 6, 9, 14, 17, 19, 23, 26, 29, 31, 33, 36, 40}
    for ln in tl["lines"]:
        if ln["id"] in key_line_ids:
            add_sfx(ln["start"], 0.22, 1046.5, "ping", 0.032)

    mixed = voice * 0.84 + bed
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.89:
        mixed *= 0.89 / peak

    out_wav = BUILD / "mix.wav"
    with wave.open(str(out_wav), "wb") as w:
        w.setparams((1, 2, sr, count, "NONE", ""))
        w.writeframes(np.rint(np.clip(mixed, -1.0, 1.0) * 32767).astype("<i2").tobytes())

    peak_db = round(20.0 * np.log10(max(np.max(np.abs(mixed)), 1e-6)), 2)
    print(f"[DONE] 混音输出 {out_wav} (peak={peak_db} dBFS, dur={count/sr:.2f}s)")
    return {"peak_dBFS": peak_db, "duration_sec": round(count / sr, 3)}


if __name__ == "__main__":
    mix()

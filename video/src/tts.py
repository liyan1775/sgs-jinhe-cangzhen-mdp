# -*- coding: utf-8 -*-
"""
v1.1 实机校准版配音合成（R1b + 全币沉底校准 + 完整 P10~P95 欧非概率分布）。
"""

import asyncio
import json
import re
import subprocess
import wave
from pathlib import Path
from typing import Dict, List

import edge_tts
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
CONFIG_PATH = ROOT / "audio_config.json"

LINES: List[Dict] = [
    # 幕1：S1_HOOK
    {"id": 1, "scene": "S1_HOOK", "text": "同样在三国杀锦盒藏珍拿一万藏珍币换高阶动态，无脑抽满要花两万六千六百枚玉筹。", "hl": ["一万藏珍币", "两万六千六百枚"]},
    {"id": 2, "scene": "S1_HOOK", "text": "而经过实机校准后的双层动态规划最优解，理想均匀均值只要三千九百一十七枚，足足省下百分之八十五点三。", "hl": ["实机校准", "三千九百一十七枚", "百分之八十五点三"]},
    {"id": 3, "scene": "S1_HOOK", "text": "更关键的是，今天我不只给你一个干巴巴的平均值，还会把欧皇到极限非酋的完整概率分布摊开给你看。", "hl": ["完整概率分布"]},
    {"id": 4, "scene": "S1_HOOK", "text": "同时结合我自己和评论区八千五百多筹的实盘样本，带你看清哪些策略是对的、哪些暗箱可能存在沉底。", "hl": ["八千五百多筹", "实盘样本"]},

    # 幕2：S2_CHEATSHEET
    {"id": 5, "scene": "S2_CHEATSHEET", "text": "先照顾赶时间的三国杀兄弟，记死这套经过实机截图修正的 v1.1 三条法则。", "hl": ["v1.1 三条法则"]},
    {"id": 6, "scene": "S2_CHEATSHEET", "text": "第一条，看刷新费定开盒：刷费一到三筹时，盒内总藏珍币大于等于一百才开。", "hl": ["一到三筹", "大于等于一百"]},
    {"id": 7, "scene": "S2_CHEATSHEET", "text": "一旦连续刷新涨到四或五筹，哪怕只有一个五十币，也要立刻开盒抽三抽，把刷费洗回一筹。", "hl": ["四或五筹", "五十币", "洗回一筹"]},
    {"id": 8, "scene": "S2_CHEATSHEET", "text": "如果体感前三抽五十币明显难出，低刷费时别碰双五十币盒，等三个五十币或单格一百币以上再开。", "hl": ["别碰双五十币盒"]},
    {"id": 9, "scene": "S2_CHEATSHEET", "text": "第二条，盒内二元追停：只要盒里有单格两百以上大奖，不管沉不沉底，都坚决追到出货立刻停手。", "hl": ["两百以上大奖", "追到出货立刻停手"]},
    {"id": 10, "scene": "S2_CHEATSHEET", "text": "最高单格不超过一百币，则固定抽满三抽十二筹直接弃盒换新。", "hl": ["不超过一百币", "三抽十二筹"]},
    {"id": 11, "scene": "S2_CHEATSHEET", "text": "第三条，资源红线：严禁用两百元宝直购玉筹，回报率只有百分之三十左右；灵气不可再生、夺宝重置券难攒，务必要慎换！", "hl": ["两百元宝直购", "灵气", "夺宝重置券"]},
    {"id": 12, "scene": "S2_CHEATSHEET", "text": "优先只换你真正溢出的功勋、地主豆和校尉将印；前四百币换满四十颗冬至龙珠，微氪白嫖每日首刷效率高达八点一六币每筹。", "hl": ["功勋、地主豆和校尉将印", "八点一六币每筹"]},
    {"id": 13, "scene": "S2_CHEATSHEET", "text": "抄完作业的三连可以先点上了，接下来三十秒看懂官方规则，再看硬核定理和最真实的欧非概率分布。", "hl": ["官方规则", "欧非概率分布"]},

    # 幕2B：S2B_RULES_EXPLAIN
    {"id": 14, "scene": "S2B_RULES_EXPLAIN", "text": "没玩过三国杀的朋友看这里：每次刷新，系统都会展示一个十格明牌锦盒，默认是七个组四格加三个组五格。", "hl": ["十格明牌锦盒", "七个组四格", "三个组五格"]},
    {"id": 15, "scene": "S2B_RULES_EXPLAIN", "text": "组四每格约百分之九点七出五十藏珍币；每次刷新还有百分之十六点三概率刷出组一到组三大奖替换一格组四，最高单格一千两百币。", "hl": ["五十藏珍币", "百分之十六点三", "一千两百币"]},
    {"id": 16, "scene": "S2B_RULES_EXPLAIN", "text": "关键机制一：点下第一抽之前，十格全明牌可见，不满意可以花玉筹刷新换掉整盒。", "hl": ["十格全明牌可见", "刷新换掉整盒"]},
    {"id": 17, "scene": "S2B_RULES_EXPLAIN", "text": "每日首次刷新免费，连刷费用按一、二、三、四、五筹递增封顶；经我实机九格未抽满验证，满三抽弃盒后确实重置回一筹，换新盒扣一筹。", "hl": ["实机九格未抽满验证", "重置回一筹", "换新盒扣一筹"]},
    {"id": 18, "scene": "S2B_RULES_EXPLAIN", "text": "关键机制二：一旦决定开抽，十张牌就会盖上打乱随机抽取，第一到第十抽费用从两筹飙到二十筹，抽满共一百一十七筹。", "hl": ["两筹飙到二十筹", "一百一十七筹"]},
    {"id": 19, "scene": "S2B_RULES_EXPLAIN", "text": "而且开抽后必须至少抽满三抽花掉十二筹，才允许放弃当前盒重新刷新，没抽完的作废。", "hl": ["至少抽满三抽", "十二筹"]},

    # 幕3：S3_BANGBANG
    {"id": 20, "scene": "S3_BANGBANG", "text": "看懂了明牌选盒、连刷涨价、暗箱抽卡、三抽锁死的规则，现在来看盒内藏着的第一个数学暗门。", "hl": ["第一个数学暗门"]},
    {"id": 21, "scene": "S3_BANGBANG", "text": "很多人直觉觉得，第六抽十二筹、第八抽二十筹太贵了，前五抽不出大奖就该止损跑路。", "hl": ["第六抽十二筹", "第八抽二十筹"]},
    {"id": 22, "scene": "S3_BANGBANG", "text": "但如果把第 k 抽的费用乘以剩余格数，算出单步等效命中成本 D_k，神奇的一幕出现了。", "hl": ["D_k"]},
    {"id": 23, "scene": "S3_BANGBANG", "text": "从第一抽到第十抽，D_k 依次是二十、三十六、四十八、五十六，第五到第八抽是四个整整齐齐的六十。", "hl": ["四个整整齐齐的六十"]},
    {"id": 24, "scene": "S3_BANGBANG", "text": "因为分母剩余格数从六格同步缩到三格，正好把十、十二、十五、二十的价格递增完全抵消！", "hl": ["六格同步缩到三格", "完全抵消"]},
    {"id": 25, "scene": "S3_BANGBANG", "text": "进一步算从第 k 抽追到命中的残余期望 E_k，它会从五十点八六单调降到二十，永远小于单步成本。", "hl": ["E_k", "五十点八六", "二十"]},
    {"id": 26, "scene": "S3_BANGBANG", "text": "这就是定理一二元追停定理：熬过前三抽后，抽五抽再跑严格劣于追到出货，要么三抽跑要么追到底。", "hl": ["定理一二元追停定理"]},

    # 幕4：S4_MDP_RESET
    {"id": 27, "scene": "S4_MDP_RESET", "text": "搞定盒内，再看盒子外面：我们用实锤的换新盒扣一筹口径，最大化长期稳态的藏珍币与玉筹比率。", "hl": ["换新盒扣一筹口径"]},
    {"id": 28, "scene": "S4_MDP_RESET", "text": "用丁克尔巴赫算法把比率优化转化为影子价格拉姆达，求解七十一态压缩外层的五状态贝尔曼方程。", "hl": ["丁克尔巴赫算法", "七十一态压缩"]},
    {"id": 29, "scene": "S4_MDP_RESET", "text": "如果只死刷两百以上大奖，效率只有一点八零币每筹；而开启洗刷费套利的最优解高达两点五八币每筹，暴涨百分之四十三点六！", "hl": ["一点八零币每筹", "两点五八币每筹", "百分之四十三点六"]},
    {"id": 30, "scene": "S4_MDP_RESET", "text": "秘诀就在这组相对势能向量 V 上：从刷费一筹涨到五筹，玩家的隐形势能亏空了十一点八三枚藏珍币。", "hl": ["十一点八三枚藏珍币"]},
    {"id": 31, "scene": "S4_MDP_RESET", "text": "所以刷到四筹以上时，拿仅含五十币的普通盒抽三抽并付一筹重置回满血状态，就是绝对正套利！", "hl": ["重置回满血状态", "绝对正套利"]},

    # 幕5：S5_VERIFY_ROI（重点升级：具体欧非概率分布 + 实盘校准 + 元宝ROI）
    {"id": 32, "scene": "S5_VERIFY_ROI", "text": "接下来是大家最关心的部分：别只盯着平均值导致心理失衡，我们跑了两千五百次试验把完整欧非概率分布画了出来。", "hl": ["两千五百次试验", "欧非概率分布"]},
    {"id": 33, "scene": "S5_VERIFY_ROI", "text": "按官网均匀概率拿一千币，中位数四百一十四筹，但欧皇前百分之十只需二百五十二筹，偏非后百分之十却要六百零三筹！", "hl": ["二百五十二筹", "四百一十四筹", "六百零三筹"]},
    {"id": 34, "scene": "S5_VERIFY_ROI", "text": "再看万币目标：官网均匀下 P10 是三千三百六十八筹，中位三千九百一十一筹，P95 极限非酋是四千六百四十七筹。", "hl": ["三千三百六十八筹", "四千六百四十七筹"]},
    {"id": 35, "scene": "S5_VERIFY_ROI", "text": "然后我们拿三份真实实盘对账：评论区两位老哥分别是四千筹六千五百币、三千九百八十筹八千四百五十币，我自己实测五百八十四筹出一千币。", "hl": ["六千五百币", "八千四百五十币", "五百八十四筹出一千币"]},
    {"id": 36, "scene": "S5_VERIFY_ROI", "text": "三份合计八千五百六十四筹平均一点八六币每筹，如果连五十币在内的所有藏珍币权重全压到零点三，模型均值正好是一点七二币每筹！", "hl": ["零点三", "一点七二币每筹"]},
    {"id": 37, "scene": "S5_VERIFY_ROI", "text": "按实盘沉底档看，一千币中位数是六百三十八筹，P10 欧皇三百九十七、P90 非酋九百三十六，所以我自己的五百八十四筹其实是偏欧的！", "hl": ["六百三十八筹", "九百三十六", "偏欧的"]},
    {"id": 38, "scene": "S5_VERIFY_ROI", "text": "最安心的结论是：哪怕全币沉底二十倍，单格两百币以上必追到底依然成立；最后两百元宝直购综合回报率仍只有三成，千万别上头。", "hl": ["两百币以上必追到底", "回报率仍只有三成"]},

    # 幕6：S6_OPENSOURCE_OUTRO
    {"id": 39, "scene": "S6_OPENSOURCE_OUTRO", "text": "我已经把 v1.1 实机校准代码、完整欧非分位数表和三档权重切换全部更新到 GitHub 开源仓库。", "hl": ["v1.1 实机校准代码", "GitHub 开源仓库"]},
    {"id": 40, "scene": "S6_OPENSOURCE_OUTRO", "text": "点开置顶评论里的免费网页计算器，输入你的刷费、盒面和存货，立刻算出你在官网均匀和实盘沉底两档下的达成把握度，记得点赞三连！", "hl": ["免费网页计算器", "达成把握度", "点赞三连"]},
]


def split_subtitle_clauses(text: str, max_len: int = 23) -> List[str]:
    raw_parts = [p.strip() for p in re.split(r"(?<=[，。；：！？])", text) if p.strip()]
    out: List[str] = []
    cur = ""
    for p in raw_parts:
        clean_p = p.rstrip("，。；：！？") if p.endswith(("，", "。")) else p
        if not cur:
            cur = clean_p
        elif len(cur) + 1 + len(clean_p) <= max_len:
            cur = cur + " " + clean_p
        else:
            out.append(cur)
            cur = clean_p
    if cur:
        out.append(cur)
    final_out: List[str] = []
    for seg in out:
        if len(seg) <= max_len + 2:
            final_out.append(seg)
        else:
            mid = len(seg) // 2
            final_out.append(seg[:mid])
            final_out.append(seg[mid:].lstrip())
    return final_out


async def synth_all(cfg: Dict):
    seg_dir = BUILD / "tts_segs"
    seg_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(2)

    async def one(item: Dict):
        mp3_path = seg_dir / f"{item['id']:02d}.mp3"
        wav_path = seg_dir / f"{item['id']:02d}.wav"
        ext_dir = cfg.get("external_audio_dir")
        if ext_dir and (Path(ext_dir) / f"{item['id']:02d}.wav").is_file():
            src_wav = Path(ext_dir) / f"{item['id']:02d}.wav"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(src_wav), "-ac", "1", "-ar", str(cfg["sample_rate"]), str(wav_path)],
                check=True,
            )
            return
        if not wav_path.is_file():
            async with sem:
                for attempt in range(4):
                    try:
                        comm = edge_tts.Communicate(item["text"], cfg["voice"], rate=cfg["rate"], pitch=cfg["pitch"])
                        await comm.save(str(mp3_path))
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        await asyncio.sleep(0.7 * (attempt + 1))
                await asyncio.sleep(0.15)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(mp3_path), "-ac", "1", "-ar", str(cfg["sample_rate"]), str(wav_path)],
                check=True,
            )

    await asyncio.gather(*(one(it) for it in LINES))


def trim_silence_and_load(wav_path: Path, sr: int) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    idx = np.where(np.abs(pcm) > 0.008)[0]
    if len(idx) == 0:
        return pcm
    pad = int(0.025 * sr)
    return pcm[max(0, int(idx[0]) - pad) : min(len(pcm), int(idx[-1]) + pad)]


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG_PATH.read_text("utf-8"))
    sr = int(cfg["sample_rate"])
    print(f">>> 1. 合成 v1.1 共 {len(LINES)} 句配音 ({cfg['voice']} {cfg['rate']})...")
    asyncio.run(synth_all(cfg))

    chunks: List[np.ndarray] = []
    cur_t = 0.25
    chunks.append(np.zeros(round(cur_t * sr), dtype=np.float32))
    timeline_lines, subtitle_cues, scenes_map = [], [], {}
    prev_scene = None

    for item in LINES:
        sc = item["scene"]
        if prev_scene is not None:
            pause = float(cfg["inter_scene_pause_sec"] if sc != prev_scene else cfg["inter_line_pause_sec"])
            chunks.append(np.zeros(round(pause * sr), dtype=np.float32))
            cur_t += pause
        arr = trim_silence_and_load(BUILD / "tts_segs" / f"{item['id']:02d}.wav", sr)
        dur = len(arr) / sr
        t_start, t_end = cur_t, cur_t + dur
        chunks.append(arr)
        cur_t = t_end

        if sc not in scenes_map:
            scenes_map[sc] = {"id": sc, "start": round(t_start, 3), "end": round(t_end, 3)}
        else:
            scenes_map[sc]["end"] = round(t_end, 3)

        timeline_lines.append({"id": item["id"], "scene": sc, "start": round(t_start, 3), "end": round(t_end, 3), "text": item["text"], "hl": item["hl"]})

        sub_parts = split_subtitle_clauses(item["text"], max_len=23)
        tot_chars = max(1, sum(len(x) for x in sub_parts))
        acc = t_start
        for sp_txt in sub_parts:
            seg_d = dur * (len(sp_txt) / tot_chars)
            subtitle_cues.append({"line_id": item["id"], "scene": sc, "start": round(acc, 3), "end": round(acc + seg_d, 3), "text": sp_txt, "hl": item["hl"]})
            acc += seg_d
        prev_scene = sc

    chunks.append(np.zeros(sr, dtype=np.float32))
    total_dur = cur_t + 1.0
    scene_list = list(scenes_map.values())
    scene_list[0]["start"] = 0.0
    for i in range(len(scene_list) - 1):
        mid = round(0.5 * (scene_list[i]["end"] + scene_list[i + 1]["start"]), 3)
        scene_list[i]["end"] = mid
        scene_list[i + 1]["start"] = mid
    scene_list[-1]["end"] = round(total_dur, 3)

    full_audio = np.concatenate(chunks)
    peak = float(np.max(np.abs(full_audio)))
    if peak > 0:
        full_audio *= 0.85 / peak
    with wave.open(str(BUILD / "voice.wav"), "wb") as w:
        w.setparams((1, 2, sr, len(full_audio), "NONE", ""))
        w.writeframes(np.rint(np.clip(full_audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())

    timeline = {"duration": round(total_dur, 3), "sample_rate": sr, "scenes": scene_list, "lines": timeline_lines, "subtitles": subtitle_cues}
    (BUILD / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] v1.1 配音合成完成！总时长 {total_dur:.2f}s，7幕 / {len(timeline_lines)}句 / {len(subtitle_cues)}条单行字幕。")
    for s in scene_list:
        mm, ss = divmod(int(round(s["start"])), 60)
        print(f"    {mm:02d}:{ss:02d} {s['id']} ({s['start']:.2f}s ~ {s['end']:.2f}s)")


if __name__ == "__main__":
    main()

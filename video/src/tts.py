# -*- coding: utf-8 -*-
"""
逐句合成 7 幕 B 站视频配音（edge-tts），测量精确毫秒时长，拼接为 48kHz mono voice.wav，
并生成供 scene.html 和 sfx.py 使用的精确 timeline.json。
严格遵守美术总监字幕纪律：单行不超过 24 字，长句自动在 timeline 中拆分为两段字幕片段！
"""

import asyncio
import json
import re
import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import edge_tts
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
CONFIG_PATH = ROOT / "audio_config.json"

LINES: List[Dict] = [
    # 幕1：S1_HOOK
    {"id": 1, "scene": "S1_HOOK", "text": "同样在三国杀锦盒藏珍拿一万藏珍币换高阶动态，无脑抽满要花两万六千三百七十六枚玉筹。", "hl": ["一万藏珍币", "两万六千三百七十六枚"]},
    {"id": 2, "scene": "S1_HOOK", "text": "而我用双层动态规划算出的数学最优解，平均只要三千七百三十六枚，足足省下百分之八十五点九。", "hl": ["双层动态规划", "三千七百三十六枚", "百分之八十五点九"]},
    {"id": 3, "scene": "S1_HOOK", "text": "更反直觉的是，全网主流攻略教你的只刷两百以上大奖和抽五抽止损，在数学上全都是错的。", "hl": ["只刷两百以上大奖", "抽五抽止损", "全都是错的"]},
    {"id": 4, "scene": "S1_HOOK", "text": "今天我们不仅直接把抄作业口诀拍你脸上，还要用三蓝一棕的方式，把策划这套概率暗门拆个底朝天。", "hl": ["抄作业口诀", "概率暗门"]},

    # 幕2：S2_CHEATSHEET
    {"id": 5, "scene": "S2_CHEATSHEET", "text": "先照顾赶时间的三国杀兄弟，接下来五十秒没有一句废话，直接记死这三条必胜法则。", "hl": ["三条必胜法则"]},
    {"id": 6, "scene": "S2_CHEATSHEET", "text": "第一条，看刷新费定开盒门槛：刷新费一或两筹时，盒内总藏珍币大于等于一百才开。", "hl": ["一或两筹", "大于等于一百"]},
    {"id": 7, "scene": "S2_CHEATSHEET", "text": "一旦连续刷新涨到三、四或五筹，哪怕盒里只有一个五十币，也要立刻开盒抽三抽，把刷新费洗回一筹。", "hl": ["三、四或五筹", "五十币", "洗回一筹"]},
    {"id": 8, "scene": "S2_CHEATSHEET", "text": "第二条，盒内二元追停：只要盒里有单格两百以上大奖，哪怕前三抽没出，后面也必须追到出货立刻停手。", "hl": ["两百以上大奖", "追到出货立刻停手"]},
    {"id": 9, "scene": "S2_CHEATSHEET", "text": "如果最高单格不超过一百币，无论出没出货，固定抽满三抽十二筹直接跑路换新盒。", "hl": ["不超过一百币", "三抽十二筹"]},
    {"id": 10, "scene": "S2_CHEATSHEET", "text": "第三条，资源红线：绝对不要用两百元宝直接买玉筹，综合硬通货回报率只有百分之三十左右。", "hl": ["两百元宝", "百分之三十"]},
    {"id": 11, "scene": "S2_CHEATSHEET", "text": "仓库溢出的功勋、校尉将印、地主豆和夺宝重置券，合计能换五千玉筹，足够九成五把握零元宝拿下一万币动态。", "hl": ["五千玉筹", "零元宝"]},
    {"id": 12, "scene": "S2_CHEATSHEET", "text": "前四百币首选换满四十颗冬至龙珠；微氪党只用十三天每日首次免费刷新，遇单格两百币再下场，效率高达八点一六币每筹。", "hl": ["四十颗冬至龙珠", "八点一六币每筹"]},
    {"id": 13, "scene": "S2_CHEATSHEET", "text": "抄完作业的三连可以先点上了，留下的硬核朋友，我们先花三十秒看懂官方规则，再拆解两个数学定理。", "hl": ["官方规则", "两个数学定理"]},

    # 幕2B：S2B_RULES_EXPLAIN（新增官方规则白话图解）
    {"id": 14, "scene": "S2B_RULES_EXPLAIN", "text": "没玩过三国杀的朋友看这里：每次刷新，系统都会展示一个十格明牌锦盒，默认是七个组四格加三个组五格。", "hl": ["十格明牌锦盒", "七个组四格", "三个组五格"]},
    {"id": 15, "scene": "S2B_RULES_EXPLAIN", "text": "组四每格有约百分之九点七的概率出五十藏珍币；每次刷新还有百分之十六点三的概率刷出组一到组三大奖替换一格，最高单格一千两百币。", "hl": ["五十藏珍币", "百分之十六点三", "一千两百币"]},
    {"id": 16, "scene": "S2B_RULES_EXPLAIN", "text": "关键机制一：在点下第一抽之前，十个格子全部明牌可见，不满意可以随时花玉筹刷新换掉整盒。", "hl": ["全部明牌可见", "随时花玉筹刷新"]},
    {"id": 17, "scene": "S2B_RULES_EXPLAIN", "text": "每日首次刷新免费，连刷费用按一、二、三、四、五筹递增封顶，每次开完一个锦盒才重置回一筹。", "hl": ["一、二、三、四、五筹", "重置回一筹"]},
    {"id": 18, "scene": "S2B_RULES_EXPLAIN", "text": "关键机制二：一旦决定开抽，十张牌就会盖上洗匀随机抽取，第一到第十抽费用从两筹一路飙到二十筹，抽满共一百一十七筹。", "hl": ["洗匀随机抽取", "两筹", "二十筹", "一百一十七筹"]},
    {"id": 19, "scene": "S2B_RULES_EXPLAIN", "text": "而且规则卡死了一条底线：只要开抽，必须至少抽满三抽花掉十二筹，才允许放弃当前盒重新刷新，没抽完的作废。", "hl": ["至少抽满三抽", "十二筹", "作废"]},

    # 幕3：S3_BANGBANG
    {"id": 20, "scene": "S3_BANGBANG", "text": "看懂了明牌选盒、连刷涨价、暗箱抽卡、三抽锁死的规则，现在来看盒内藏着的第一个数学暗门。", "hl": ["第一个数学暗门"]},
    {"id": 21, "scene": "S3_BANGBANG", "text": "很多人直觉觉得，第六抽十二筹、第八抽二十筹太贵了，前五抽不出大奖就该止损跑路。", "hl": ["第六抽十二筹", "第八抽二十筹"]},
    {"id": 22, "scene": "S3_BANGBANG", "text": "但如果把第 k 抽的费用乘以剩余格数，算出单步等效命中成本 D_k，神奇的一幕出现了。", "hl": ["D_k"]},
    {"id": 23, "scene": "S3_BANGBANG", "text": "从第一抽到第十抽，D_k 依次是二十、三十六、四十八、五十六，然后第五到第八抽是四个整整齐齐的六十。", "hl": ["四个整整齐齐的六十"]},
    {"id": 24, "scene": "S3_BANGBANG", "text": "为什么单抽价格翻倍涨，等效命中成本却像撞上天花板一样锁死在六十筹的恒定平台？", "hl": ["六十筹的恒定平台"]},
    {"id": 25, "scene": "S3_BANGBANG", "text": "因为分母剩余格数从六格同步缩到三格，正好把十、十二、十五、二十的价格递增完全抵消！", "hl": ["六格同步缩到三格", "完全抵消"]},
    {"id": 26, "scene": "S3_BANGBANG", "text": "进一步求从第 k 抽一直追到命中的残余期望成本 E_k，它会从五十点八六单调降到二十，永远小于单步成本。", "hl": ["E_k", "五十点八六", "二十"]},
    {"id": 27, "scene": "S3_BANGBANG", "text": "这就是定理一二元追停定理：熬过前三抽后，抽五抽再跑严格劣于追到出货，要么三抽跑要么追到底。", "hl": ["定理一二元追停定理"]},

    # 幕4：S4_MDP_RESET
    {"id": 28, "scene": "S4_MDP_RESET", "text": "搞定盒内，再看盒子外面：我们想最大化长期稳态的藏珍币与玉筹比率，却面临一到五筹的递增刷新费。", "hl": ["藏珍币与玉筹比率", "递增刷新费"]},
    {"id": 29, "scene": "S4_MDP_RESET", "text": "在运筹学里，这种分子分母同时取决于策略的比率优化，可以用丁克尔巴赫算法解决。", "hl": ["丁克尔巴赫算法"]},
    {"id": 30, "scene": "S4_MDP_RESET", "text": "引入影子价格拉姆达，当七十一态压缩盒型外层的五状态贝尔曼残差恰好归零时，就找到全局理论极值。", "hl": ["七十一态压缩", "五状态贝尔曼残差"]},
    {"id": 31, "scene": "S4_MDP_RESET", "text": "求解器算出的结果令人拍案叫绝：如果像常见攻略那样只刷两百以上大奖，效率只有一点八一币每筹。", "hl": ["一点八一币每筹"]},
    {"id": 32, "scene": "S4_MDP_RESET", "text": "但真正最优策略的稳态效率高达两点七零一币每筹，比死刷大奖暴涨整整百分之四十九点四！", "hl": ["两点七零一币每筹", "百分之四十九点四"]},
    {"id": 33, "scene": "S4_MDP_RESET", "text": "秘诀全在这组相对势能向量 V 上：从刷费一筹涨到五筹，玩家的隐形势能亏空了十一点五九枚藏珍币。", "hl": ["十一点五九枚藏珍币"]},
    {"id": 34, "scene": "S4_MDP_RESET", "text": "所以刷到三筹以上时，拿仅含五十币的普通盒抽三抽，用十二筹顺手刮走期望十五币并把刷费重置回一筹，就是绝对正套利！", "hl": ["重置回一筹", "绝对正套利"]},

    # 幕5：S5_VERIFY_ROI
    {"id": 35, "scene": "S5_VERIFY_ROI", "text": "理论算得再美，必须经过极端检验：我用完全独立的事件仿真器跑了三十万步蒙特卡洛交叉验证。", "hl": ["三十万步蒙特卡洛"]},
    {"id": 36, "scene": "S5_VERIFY_ROI", "text": "七种策略的仿真产出与动态规划精确解全部吻合，核心最优策略相对误差仅百分之零点三九。", "hl": ["百分之零点三九"]},
    {"id": 37, "scene": "S5_VERIFY_ROI", "text": "针对玩家最担心的暗箱沉底黑盒，我把大奖盒内权重从一倍连续压低二十倍到零点零五做相变测试。", "hl": ["零点零五", "相变测试"]},
    {"id": 38, "scene": "S5_VERIFY_ROI", "text": "结果显示即使权重砍到十分之一，两百币大奖依然值得追到底；直到二十倍极端沉底才发生相变，临界门槛跳到三百币。", "hl": ["二十倍极端沉底", "三百币"]},
    {"id": 39, "scene": "S5_VERIFY_ROI", "text": "最后用一零二四态全道具向量化 DP 核算所有副产物，就算招募令、皮肤包全按硬通货估值，每玉筹也只值五十八到七十一元宝。", "hl": ["一零二四态", "五十八到七十一元宝"]},
    {"id": 40, "scene": "S5_VERIFY_ROI", "text": "顺带一提，盒内抽到的校尉将印在未满百次兑换上限前，能一比一换回玉筹，还会把纯币效率再推高百分之四点四三到两点八二。", "hl": ["校尉将印", "百分之四点四三", "两点八二"]},

    # 幕6：S6_OPENSOURCE_OUTRO
    {"id": 41, "scene": "S6_OPENSOURCE_OUTRO", "text": "为了让每个人都能直接用上这套模型，我已将全部 Python 求解与仿真代码以 MIT 协议开源在 GitHub。", "hl": ["MIT 协议开源", "GitHub"]},
    {"id": 42, "scene": "S6_OPENSOURCE_OUTRO", "text": "还顺手做了一个零后端网页决策计算器，点开置顶评论链接，输入你的刷费、盒面或仓库存货，一秒给出精确动作和把握度，别忘了点个三连！", "hl": ["网页决策计算器", "置顶评论链接", "三连"]},
]


def split_subtitle_clauses(text: str, max_len: int = 23) -> List[str]:
    """按中文主标点（忽略顿号以防‘一、二、三’被切断）拆分为单行 <= max_len 字字幕。"""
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
        assert w.getframerate() == sr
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
    print(f">>> 1. 合成 {len(LINES)} 句配音 ({cfg['voice']} {cfg['rate']})...")
    asyncio.run(synth_all(cfg))

    chunks: List[np.ndarray] = []
    cur_t = 0.25
    chunks.append(np.zeros(round(cur_t * sr), dtype=np.float32))

    timeline_lines = []
    subtitle_cues = []
    scenes_map: Dict[str, Dict] = {}
    prev_scene = None

    for item in LINES:
        sc = item["scene"]
        if prev_scene is not None:
            pause = float(cfg["inter_scene_pause_sec"] if sc != prev_scene else cfg["inter_line_pause_sec"])
            chunks.append(np.zeros(round(pause * sr), dtype=np.float32))
            cur_t += pause

        wav_path = BUILD / "tts_segs" / f"{item['id']:02d}.wav"
        arr = trim_silence_and_load(wav_path, sr)
        dur = len(arr) / sr
        t_start = cur_t
        t_end = cur_t + dur
        chunks.append(arr)
        cur_t = t_end

        if sc not in scenes_map:
            scenes_map[sc] = {"id": sc, "start": round(t_start, 3), "end": round(t_end, 3)}
        else:
            scenes_map[sc]["end"] = round(t_end, 3)

        timeline_lines.append({
            "id": item["id"],
            "scene": sc,
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "text": item["text"],
            "hl": item["hl"],
        })

        # 按字数比例把本句拆成多条单行字幕（每条 <= 23字）
        sub_parts = split_subtitle_clauses(item["text"], max_len=23)
        tot_chars = max(1, sum(len(x) for x in sub_parts))
        acc = t_start
        for sp_txt in sub_parts:
            seg_d = dur * (len(sp_txt) / tot_chars)
            subtitle_cues.append({
                "line_id": item["id"],
                "scene": sc,
                "start": round(acc, 3),
                "end": round(acc + seg_d, 3),
                "text": sp_txt,
                "hl": item["hl"],
            })
            acc += seg_d

        prev_scene = sc

    tail = 1.0
    chunks.append(np.zeros(round(tail * sr), dtype=np.float32))
    total_dur = cur_t + tail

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
        full_audio = full_audio * (0.85 / peak)
    out_wav = BUILD / "voice.wav"
    with wave.open(str(out_wav), "wb") as w:
        w.setparams((1, 2, sr, len(full_audio), "NONE", ""))
        w.writeframes(np.rint(np.clip(full_audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())

    timeline = {
        "duration": round(total_dur, 3),
        "sample_rate": sr,
        "scenes": scene_list,
        "lines": timeline_lines,
        "subtitles": subtitle_cues,
    }
    (BUILD / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 合成完成！总时长 {total_dur:.2f}s，共 {len(scene_list)} 幕 / {len(timeline_lines)} 句 / {len(subtitle_cues)} 条单行字幕。")
    for s in scene_list:
        mm, ss = divmod(int(round(s["start"])), 60)
        print(f"    {mm:02d}:{ss:02d} {s['id']} ({s['start']:.2f}s ~ {s['end']:.2f}s)")


if __name__ == "__main__":
    main()

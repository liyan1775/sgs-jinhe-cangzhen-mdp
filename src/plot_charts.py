# -*- coding: utf-8 -*-
"""
《三国杀OL》2026冬至「锦盒藏珍」科研图表生成脚本
从 results_summary.json 读取精确求解与蒙特卡洛结果，生成 4 张 160 DPI 中文高清科研图表：
1. fig1_strategy_comparison.png
2. fig2_bangbang_structure.png
3. fig3_alpha_phase_transition.png
4. fig4_target_cost_distribution.png
输出至 figures/ 并同步复制至 Artifact 目录。
"""

import json
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np

# 配置 Windows 中文字体与负号显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
FIG_DIR = os.path.join(REPO_ROOT, "figures")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def load_summary():
    with open(os.path.join(RESULTS_DIR, "results_summary.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def save_both(fig, filename: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    p1 = os.path.join(FIG_DIR, filename)
    fig.savefig(p1, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[CHART] Saved {filename}")


def plot_fig1(data: dict):
    """7种策略单位产出与千币期望成本对比双子图。"""
    pc = data["policy_comparison"]
    lam_star = data["exact_coin_models"]["R1"]["lambda_star"]

    items = [
        ("S0_full10", "S0 无脑全清(10抽)", pc["S0_full10"]["ratio_coin_per_筹"], "#94a3b8"),
        ("S2_blind5", "S2 无脑前5抽", pc["S2_blind5"]["ratio_coin_per_筹"], "#64748b"),
        ("S4_150_3draw", "S4 150币抽3抽", pc["S4_150_3draw"]["ratio_coin_per_筹"], "#475569"),
        ("S1_blind3", "S1 无脑前3抽", pc["S1_blind3"]["ratio_coin_per_筹"], "#3b82f6"),
        ("S3_200_chase", "S3 ≥200币追大奖", pc["S3_200_chase"]["ratio_coin_per_筹"], "#0ea5e9"),
        ("S_simple", "S_simple 简明三行法则", pc["S_simple"]["ratio_coin_per_筹"], "#f59e0b"),
        ("S_star", "S* 精确MDP理论极限", lam_star, "#dc2626"),
    ]
    labels = [x[1] for x in items]
    effs = [x[2] for x in items]
    costs_1000 = [1000.0 / e for e in effs]
    colors = [x[3] for x in items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    y_pos = np.arange(len(items))

    # 左图：单位玉筹产出 (藏珍币/玉筹)
    bars1 = ax1.barh(y_pos, effs, color=colors, height=0.62, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=10)
    ax1.set_xlabel("单位玉筹产出（藏珍币 / 玉筹）", fontsize=11, fontweight="bold")
    ax1.set_title("图1a：各策略长期稳态产出效率对比", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlim(0, max(effs) * 1.24)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    for bar, val in zip(bars1, effs):
        ax1.text(val + 0.05, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9.5, fontweight="bold")

    # 标注阶梯重置红利 (+49.4%)
    ax1.annotate(
        "刷费阶梯重置套利\n比S3提升 +49.4%",
        xy=(effs[6], 6),
        xytext=(1.75, 4.35),
        fontsize=9,
        color="#b91c1c",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#ef4444", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2),
    )

    # 右图：达成 1000 藏珍币期望消耗玉筹
    bars2 = ax2.barh(y_pos, costs_1000, color=colors, height=0.62, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(items))
    ax2.set_xlabel("达成 1000 藏珍币期望消耗（玉筹）", fontsize=11, fontweight="bold")
    ax2.set_title("图1b：达成 1000 藏珍币目标成本对比", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlim(0, max(costs_1000) * 1.22)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    for bar, val in zip(bars2, costs_1000):
        ax2.text(val + 40, bar.get_y() + bar.get_height() / 2, f"{val:.1f} 筹", va="center", fontsize=9.5, fontweight="bold")

    save_pct = (1.0 - costs_1000[6] / costs_1000[0]) * 100.0
    ax2.annotate(
        f"较S0无脑全清\n节省 {save_pct:.1f}% 玉筹",
        xy=(costs_1000[6], 6),
        xytext=(1150, 4.5),
        fontsize=9,
        color="#b91c1c",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#ef4444", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2),
    )

    fig.suptitle("《三国杀OL》锦盒藏珍：7种抽取策略数学效率与成本全景对比", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_both(fig, "fig1_strategy_comparison.png")


def plot_fig2(data: dict):
    """单抽成本、等效命中成本 D_k 与追奖残余期望 E_k 结构图。"""
    bb = data["bang_bang"]
    ks = np.arange(1, 11)
    c_k = np.array(bb["draw_costs"], dtype=float)
    D_k = np.array(bb["D_k"], dtype=float)
    E_k = np.array(bb["E_k"], dtype=float)

    fig, ax1 = plt.subplots(figsize=(10.5, 5.4))

    # 背景高亮第3抽禁区与60-60-60-60平台
    ax1.axvspan(0.7, 3.3, color="#fee2e2", alpha=0.45, label="前3抽强制沉没区（禁止弃盒）")
    ax1.axvspan(4.7, 8.3, color="#fef3c7", alpha=0.55, label="D_k = 60 恒定平台（第5~8抽）")

    ax1.plot(ks, D_k, "o-", color="#dc2626", lw=2.4, ms=7, label="单步等效命中成本 $D_k = (11-k)c_k$")
    ax1.plot(ks, E_k, "s--", color="#2563eb", lw=2.4, ms=7, label="从第$k$抽追至命中期望残余成本 $E_k$")

    # 柱状图展示单抽成本 c_k
    ax2 = ax1.twinx()
    ax2.bar(ks, c_k, width=0.38, color="#64748b", alpha=0.32, label="第$k$抽直接费用 $c_k$（右轴）")
    ax2.set_ylabel("单抽玉筹费用 $c_k$（右轴）", fontsize=11, color="#475569", fontweight="bold")
    ax2.set_ylim(0, 32)

    for k, d, e, c in zip(ks, D_k, E_k, c_k):
        ax1.text(k, d + 1.6, f"{int(d)}", ha="center", va="bottom", fontsize=9, color="#b91c1c", fontweight="bold")
        if k >= 4:
            ax1.text(k, e - 3.3, f"{e:.1f}", ha="center", va="top", fontsize=8.8, color="#1d4ed8", fontweight="bold")
        ax2.text(k, c + 0.5, f"{int(c)}", ha="center", va="bottom", fontsize=8.5, color="#334155")

    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"第{k}抽" for k in ks], fontsize=10)
    ax1.set_ylabel("玉筹期望成本（左轴）", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 72)
    ax1.grid(True, linestyle="--", alpha=0.45)

    ax1.annotate(
        "定理一（二元追停）：\n第4~9抽恒有 $E_k < D_k$ 且严格递减\n→ 一旦熬过第3抽，抽5/6抽再跑严格劣于追到底！",
        xy=(6.0, 48.0),
        xytext=(3.7, 13.0),
        fontsize=9.2,
        color="#1e3a8a",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#eff6ff", ec="#3b82f6", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.8, framealpha=0.95)
    ax1.set_title("图2：锦盒藏珍单抽阶梯成本与二元追停定理结构证明", fontsize=12.8, fontweight="bold", pad=12)

    plt.tight_layout()
    save_both(fig, "fig2_bangbang_structure.png")


def plot_fig3(data: dict):
    """大奖权重衰减系数 alpha 敏感性相变曲线。"""
    alpha_list = data["alpha_sensitivity"]
    alphas = [x["alpha"] for x in alpha_list]
    lams = [x["lambda_star"] for x in alpha_list]
    # 第3抽未中后追奖临界 J (n50=0)
    chase_j = []
    for x in alpha_list:
        js = [int(k.split("=")[1]) for k, v in x["chase_after_3_miss"].items() if v.get("rem_n50=0") == "DRAW"]
        chase_j.append(min(js) if js else 999)

    fig, ax1 = plt.subplots(figsize=(10.0, 5.2))
    ax1.plot(alphas, lams, "o-", color="#dc2626", lw=2.5, ms=8, label="最优策略产出效率 $\\lambda^*(\\alpha)$（藏珍币/玉筹）")
    ax1.set_xlabel("大奖盒内抽中权重系数 $\\alpha$（1.0=完全均匀，0.05=极端沉底黑盒）", fontsize=11, fontweight="bold")
    ax1.set_ylabel("最优期望产出 $\\lambda^*$（藏珍币/玉筹）", fontsize=11, color="#b91c1c", fontweight="bold")
    ax1.set_xlim(1.05, 0.0)  # 从左到右展示权重变黑过程
    ax1.set_ylim(1.85, 2.85)
    ax1.grid(True, linestyle="--", alpha=0.45)

    for a, l in zip(alphas, lams):
        ax1.text(a, l + 0.03, f"{l:.2f}", ha="center", va="bottom", fontsize=9, color="#b91c1c", fontweight="bold")

    ax2 = ax1.twinx()
    ax2.step(alphas, chase_j, where="mid", color="#2563eb", lw=2.2, ls="--", marker="s", ms=6, label="第3抽未中后继续追奖的最小大奖门槛 $J_{\\min}$")
    ax2.set_ylabel("第3抽未中追奖最小门槛（藏珍币）", fontsize=11, color="#1d4ed8", fontweight="bold")
    ax2.set_ylim(140, 360)
    ax2.set_yticks([200, 300])

    # 高亮 alpha<=0.05 相变区
    ax1.axvspan(0.0, 0.08, color="#dbeafe", alpha=0.55)
    ax1.annotate(
        "相变临界区 ($\\alpha \\leq 0.05$)：\n极端沉底时 200 币大奖\n第3抽未中应直接弃盒，\n追奖门槛跃升至 $\\geq 300$ 币",
        xy=(0.05, 2.054),
        xytext=(0.38, 1.98),
        fontsize=9,
        color="#1e3a8a",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#eff6ff", ec="#3b82f6", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9.2, framealpha=0.95)
    ax1.set_title("图3：黑盒防沉底鲁棒性分析（权重衰减 $\\alpha$ 对效率与追奖临界门槛的影响）", fontsize=12.5, fontweight="bold", pad=12)

    plt.tight_layout()
    save_both(fig, "fig3_alpha_phase_transition.png")


def plot_fig4(data: dict):
    """1000 藏珍币与 10000 藏珍币目标在 S* 策略下的消耗分布直方图 + CDF。"""
    s1000 = np.array(data["plot_samples"]["S_star_1000"], dtype=float)
    s10000 = np.array(data["plot_samples"]["S_star_10000"], dtype=float)
    st1000 = data["target_distributions"]["S_star_R1"]["1000"]
    st10000 = data["target_distributions"]["S_star_R1"]["10000"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    for ax, arr, st, title in [
        (ax1, s1000, st1000, "图4a：目标 1000 藏珍币（皮肤/7选1动态）玉筹消耗分布"),
        (ax2, s10000, st10000, "图4b：目标 10000 藏珍币（4选1高阶动态）玉筹消耗分布"),
    ]:
        ax.hist(arr, bins=32, density=True, color="#3b82f6", alpha=0.55, edgecolor="#1e40af", lw=0.6, label="概率密度直方图")
        ax.set_xlabel("所需总玉筹（含刷新费）", fontsize=10.8, fontweight="bold")
        ax.set_ylabel("概率密度", fontsize=10.8, color="#1e40af", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)

        # 右轴画 CDF
        ax_cdf = ax.twinx()
        sorted_x = np.sort(arr)
        cdf_y = np.arange(1, len(sorted_x) + 1) / len(sorted_x) * 100.0
        ax_cdf.plot(sorted_x, cdf_y, color="#dc2626", lw=2.0, label="累计达成概率 CDF (%)")
        ax_cdf.set_ylabel("累计达成概率 (%)", fontsize=10.5, color="#b91c1c", fontweight="bold")
        ax_cdf.set_ylim(0, 105)

        # 垂直标记 Mean / P50 / P90 / P95
        for key, lbl, col, ls in [
            ("p50", f"P50={st['p50']:.0f}", "#059669", ":"),
            ("mean_cost", f"均值={st['mean_cost']:.0f}", "#111827", "-."),
            ("p90", f"P90={st['p90']:.0f}", "#d97706", "--"),
            ("p95", f"P95={st['p95']:.0f}", "#b91c1c", "-"),
        ]:
            val = st[key]
            ax.axvline(val, color=col, linestyle=ls, lw=1.6, label=lbl)

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_cdf.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.4, framealpha=0.92)

    fig.suptitle(f"最优策略 S* 下核心兑换目标的蒙特卡洛玉筹消耗概率分布（N={st1000['n_trials']:,}次试验）", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_both(fig, "fig4_target_cost_distribution.png")


def main():
    data = load_summary()
    plot_fig1(data)
    plot_fig2(data)
    plot_fig3(data)
    plot_fig4(data)
    print("[DONE] 全部 4 张图表生成完毕。")


if __name__ == "__main__":
    main()

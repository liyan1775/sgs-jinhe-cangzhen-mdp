# -*- coding: utf-8 -*-
"""
生成 v1.1 实机校准科研图表（写入 figures/）：
1. fig1_strategy_comparison.png (R1b 统一口径)
2. fig2_bangbang_structure.png (60-60-60-60 平台)
3. fig3_alpha_phase_transition.png (全币沉底 alpha_all 曲线 + 3份实盘标注)
4. fig4_target_cost_distribution.png (双情景欧非概率分布叠加：官网均匀 α=1.0 vs 实盘校准 α=0.30 + UP主 584 筹)
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO_ROOT, "figures")
RESULTS_PATH = os.path.join(REPO_ROOT, "results", "results_summary.json")
SAMPLES_PATH = os.path.join(REPO_ROOT, "video", "build", "mc_samples_v11.json")


def save_fig(fig, name: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[CHART v1.1] Saved {name}")


def plot_fig1(d):
    pc = d["r1b_policy_comparison"]
    lam_star = d["r1b_allcoin_curve"][0]["lambda_star"]
    items = [
        ("S0 全清10格", pc["S0_full10"]["ratio_coin_per_筹"], "#94a3b8"),
        ("S2 盲抽前5抽", pc["S2_blind5"]["ratio_coin_per_筹"], "#64748b"),
        ("S1 盲抽前3抽", pc["S1_blind3"]["ratio_coin_per_筹"], "#3b82f6"),
        ("S3 只追≥200大奖", pc["S3_200_chase"]["ratio_coin_per_筹"], "#0ea5e9"),
        ("S_simple R1b三行", pc["S_simple_R1b"]["ratio_coin_per_筹"], "#f59e0b"),
        ("S* R1b理论极值", lam_star, "#dc2626"),
    ]
    labels = [x[0] for x in items]
    effs = [x[1] for x in items]
    costs = [1000.0 / e for e in effs]
    cols = [x[2] for x in items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    y = np.arange(len(items))
    b1 = ax1.barh(y, effs, color=cols, height=0.6)
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=10)
    ax1.set_xlabel("单位玉筹产出（藏珍币 / 玉筹）", fontsize=11, fontweight="bold")
    ax1.set_title("图1a：R1b实锤口径下各策略效率对比", fontsize=12, fontweight="bold")
    ax1.set_xlim(0, 3.15); ax1.grid(axis="x", linestyle="--", alpha=0.45)
    for bar, v in zip(b1, effs):
        ax1.text(v + 0.04, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontweight="bold")

    b2 = ax2.barh(y, costs, color=cols, height=0.6)
    ax2.set_yticks(y); ax2.set_yticklabels([""] * len(items))
    ax2.set_xlabel("达成 1,000 藏珍币期望消耗（玉筹）", fontsize=11, fontweight="bold")
    ax2.set_title("图1b：达成 1,000 藏珍币期望成本", fontsize=12, fontweight="bold")
    ax2.set_xlim(0, 3200); ax2.grid(axis="x", linestyle="--", alpha=0.45)
    for bar, v in zip(b2, costs):
        ax2.text(v + 40, bar.get_y() + bar.get_height() / 2, f"{v:.1f} 筹", va="center", fontweight="bold")

    fig.suptitle("《三国杀OL》锦盒藏珍 v1.1（R1b 实锤重置付 1 筹口径）", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout(); save_fig(fig, "fig1_strategy_comparison.png")


def plot_fig2(d):
    bb = d["bang_bang"]
    ks = np.arange(1, 11)
    fig, ax1 = plt.subplots(figsize=(10.2, 5.2))
    ax1.axvspan(0.7, 3.3, color="#fee2e2", alpha=0.45, label="前3抽强制沉没区（禁止弃盒）")
    ax1.axvspan(4.7, 8.3, color="#fef3c7", alpha=0.55, label="D_k = 60 恒定平台（第5~8抽）")
    ax1.plot(ks, bb["D_k"], "o-", color="#dc2626", lw=2.4, ms=7, label="单步等效命中成本 D_k=(11-k)c_k")
    ax1.plot(ks, bb["E_k"], "s--", color="#2563eb", lw=2.4, ms=7, label="追至命中期望残余成本 E_k")
    ax2 = ax1.twinx()
    ax2.bar(ks, bb["draw_costs"], width=0.36, color="#64748b", alpha=0.3, label="单抽费用 c_k（右轴）")
    ax2.set_ylabel("单抽玉筹费用 c_k", fontsize=11, color="#475569", fontweight="bold"); ax2.set_ylim(0, 32)
    ax1.set_xticks(ks); ax1.set_xticklabels([f"第{k}抽" for k in ks])
    ax1.set_ylabel("玉筹期望成本", fontsize=11, fontweight="bold"); ax1.set_ylim(0, 72)
    ax1.grid(True, linestyle="--", alpha=0.45)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    ax1.set_title("图2：单抽阶梯费用与二元追停定理（60-60-60-60 平台）", fontsize=12.5, fontweight="bold")
    plt.tight_layout(); save_fig(fig, "fig2_bangbang_structure.png")


def plot_fig3(d):
    curve = d["r1b_allcoin_curve"]
    xs = [x["alpha_all"] for x in curve]
    ys = [x["lambda_star"] for x in curve]
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    ax.plot(xs, ys, "o-", color="#dc2626", lw=2.6, ms=8, label="R1b 全币沉底理论最优 λ*(α_all)")
    ax.axhspan(1.625, 2.123, color="#fef3c7", alpha=0.55, label="3份实盘样本区间 (1.625 ~ 2.123)")
    for nm, ratio, col, off in [("@敌法玛吉纳 4000筹→6500币", 1.625, "#7c3aed", -0.09),
                                ("UP主 584筹→1000币", 1.712, "#059669", 0.05),
                                ("@平明客 3980筹→8450币", 2.123, "#0284c7", 0.05)]:
        ax.axhline(ratio, color=col, ls="--", lw=1.4, alpha=0.8)
        ax.text(0.98, ratio + off, f"{nm} ({ratio:.3f})", ha="right", fontsize=8.8, color=col, fontweight="bold")
    ax.set_xlim(1.05, 0.0); ax.set_ylim(1.30, 2.80)
    ax.set_xlabel("全藏珍币格盒内权重系数 α_all（1.0=完全均匀，0.30≈实盘校准）", fontsize=11, fontweight="bold")
    ax.set_ylabel("长期稳态效率（藏珍币 / 玉筹）", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45); ax.legend(loc="upper right", fontsize=9.2)
    ax.set_title("图3：全币沉底模型（R1b）与 3 份玩家实盘数据（8,564筹）拟合对照", fontsize=12.5, fontweight="bold")
    plt.tight_layout(); save_fig(fig, "fig3_alpha_phase_transition.png")


def plot_fig4(d, smp):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    for ax, tgt, title, up_pt in [
        (ax1, "1000", "图4a：达成 1,000 藏珍币玉筹消耗概率分布（含实测点）", 584),
        (ax2, "10000", "图4b：达成 10,000 藏珍币（4选1高阶动态）分布", None),
    ]:
        u_arr = np.array(smp["uniform"][tgt])
        c_arr = np.array(smp["calibrated"][tgt])
        su = d["target_distributions_v11"]["R1b_uniform_a100"][tgt]
        sc = d["target_distributions_v11"]["R1b_calibrated_a030"][tgt]

        ax.hist(u_arr, bins=30, density=True, color="#10b981", alpha=0.42, edgecolor="#047857", lw=0.5,
                label=f"官网均匀 R1b (α=1.0) | P10={su['p10']:.0f}, P50={su['p50']:.0f}, P90={su['p90']:.0f}")
        ax.hist(c_arr, bins=30, density=True, color="#f59e0b", alpha=0.42, edgecolor="#b45309", lw=0.5,
                label=f"实盘校准 R1b (α=0.30) | P10={sc['p10']:.0f}, P50={sc['p50']:.0f}, P90={sc['p90']:.0f}")

        ax.axvline(su["p50"], color="#047857", ls="--", lw=1.6)
        ax.axvline(sc["p50"], color="#b45309", ls="--", lw=1.6)
        if up_pt is not None:
            ax.axvline(up_pt, color="#dc2626", ls="-", lw=2.2, label=f"UP主实测：{up_pt} 筹")

        ax.set_xlabel("所需总玉筹（含刷新费）", fontsize=10.8, fontweight="bold")
        ax.set_ylabel("概率密度", fontsize=10.8, fontweight="bold")
        ax.set_title(title, fontsize=11.4, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    fig.suptitle("欧非完整概率分布对照（N=2,500 次独立试验，打破只盯均值误区）", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout(); save_fig(fig, "fig4_target_cost_distribution.png")


def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        d = json.load(f)
    with open(SAMPLES_PATH, "r", encoding="utf-8") as f:
        smp = json.load(f)
    plot_fig1(d); plot_fig2(d); plot_fig3(d); plot_fig4(d, smp)


if __name__ == "__main__":
    main()

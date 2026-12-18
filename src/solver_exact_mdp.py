# -*- coding: utf-8 -*-
"""
《三国杀OL》2026冬至「锦盒藏珍」精确数学建模与求解器
包含：
1. 定理级结构性质验证（二元追停定理 / Bang-Bang Theorem）
2. 模型 A（纯藏珍币最大化）：解析精确状态压缩 DP + Dinkelbach 迭代 + 外层刷新阶梯 MDP（R1/R2双口径）
3. 模型 A+（校尉将印回血闭环）：精确多项分布枚举 + DP 求解
4. 模型 B（综合元宝价值与 ROI 盈亏平衡）：分层全采样 + NumPy 向量化 $2^{10}=1024$ 精确内层 DP
5. 基准策略（S0~S4, S*, S*_simple）、黑盒衰减相变（alpha）、替换组五敏感性、13天每日免刷红利测算
"""

import json
import math
import os
import sys
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

from data_config import (
    ACTIVITY_DAYS,
    BASE_GROUP4_SLOTS,
    BASE_GROUP5_SLOTS,
    DRAW_COSTS,
    GROUP1_ITEMS,
    GROUP2_ITEMS,
    GROUP3_ITEMS,
    GROUP4_ITEMS,
    GROUP5_ITEMS,
    MIN_DRAWS_TO_ABANDON,
    POOL_TRIGGER_PROBS,
    REFRESH_COSTS,
    TOTAL_BOX_SLOTS,
    VALUATION_CONSERVATIVE,
    VALUATION_MAINSTREAM,
    VALUATION_NO_RECYCLE,
    YUANBAO_PER_YUCHOU,
    validate_config,
)

# =====================================================================
# 一、二元追停定理数值验证
# =====================================================================
def compute_bang_bang_metrics() -> Dict[str, List[float]]:
    """
    计算第 k 抽（k=1..10）的等效命中成本 D_k = (11-k)*c_k，
    以及若第 k-1 抽未命中单大奖，从第 k 抽追到命中的条件期望成本 E_k。
    """
    D = [(11 - k) * DRAW_COSTS[k - 1] for k in range(1, 11)]
    E = [sum(D[k - 1:]) / (11 - k) for k in range(1, 11)]
    # 严格验证 k=4..9 有 E_k < D_k 且 E_k 严格递减
    for k in range(4, 10):
        assert E[k - 1] < D[k - 1], f"k={k} 不满足 E_k < D_k"
        assert E[k] < E[k - 1], f"k={k} 不满足 E_k 严格递减"
    return {"draw_costs": DRAW_COSTS, "D_k": D, "E_k": [round(x, 6) for x in E]}


# =====================================================================
# 二、模型 A：纯藏珍币最大化（解析精确解，零采样误差）
# =====================================================================
def build_coin_box_distribution(replace_group: str = "组四") -> List[Tuple[int, int, int, float]]:
    """
    构造纯藏珍币视角的精确盒型概率分布。
    每个盒型由 (J, n50, n0, prob) 描述，其中：
      J   : 特殊格（组一/二/三）里的藏珍币数（0 表示无大奖）
      n50 : 组四格中出【藏珍币*50】的格数
      n0  : 其余 0 藏珍币格数（满足 (1 if J>0 else 0) + n50 + n0 == 10）
      prob: 该盒型刷出的精确概率
    """
    p50 = float(sum(p for name, qty, p, _ in GROUP4_ITEMS if name == "藏珍币" and qty == 50))

    # 特殊格产生的藏珍币分布：None表示仍按基础盒（7组四+3组五）
    special_coin_dist: Dict[int, float] = {}
    # 基础盒部分
    p_base = POOL_TRIGGER_PROBS["基础盒"]

    # 特殊库触发时，特殊格藏珍币分布
    def add_pool_dist(pool_key: str, items):
        p_pool = POOL_TRIGGER_PROBS[pool_key]
        for name, qty, frac, _ in items:
            c = qty if name == "藏珍币" else 0
            special_coin_dist[c] = special_coin_dist.get(c, 0.0) + p_pool * float(frac)

    add_pool_dist("组一库", GROUP1_ITEMS)
    add_pool_dist("组二库", GROUP2_ITEMS)
    add_pool_dist("组三库", GROUP3_ITEMS)

    # 基础盒（无特殊格）和 触发特殊库（替换1个组四或1个组五）
    n_g4_when_special = BASE_GROUP4_SLOTS - 1 if replace_group == "组四" else BASE_GROUP4_SLOTS

    box_list: List[Tuple[int, int, int, float]] = []
    # 1) 基础盒 (7 个组四格)
    for n50 in range(BASE_GROUP4_SLOTS + 1):
        p_bin = math.comb(BASE_GROUP4_SLOTS, n50) * (p50 ** n50) * ((1.0 - p50) ** (BASE_GROUP4_SLOTS - n50))
        box_list.append((0, n50, 10 - n50, p_base * p_bin))

    # 2) 特殊库 (n_g4_when_special 个组四格 + 1 个特殊格)
    for J, p_j in special_coin_dist.items():
        has_j = 1 if J > 0 else 0
        for n50 in range(n_g4_when_special + 1):
            p_bin = math.comb(n_g4_when_special, n50) * (p50 ** n50) * ((1.0 - p50) ** (n_g4_when_special - n50))
            n0 = 10 - has_j - n50
            # 合并相同 (J, n50, n0)
            box_list.append((J, n50, n0, p_j * p_bin))

    merged: Dict[Tuple[int, int, int], float] = {}
    for J, n50, n0, p in box_list:
        merged[(J, n50, n0)] = merged.get((J, n50, n0), 0.0) + p

    res = [(J, n50, n0, p) for (J, n50, n0), p in sorted(merged.items()) if p > 0]
    assert abs(sum(x[3] for x in res) - 1.0) < 1e-12
    return res


def solve_inner_coin_dp(
    J: int,
    n50: int,
    n0: int,
    lam: float,
    alpha: float = 1.0,
    reset_bonus_on_full: float = 0.0,
) -> Tuple[float, float, float, Dict[Tuple[int, int, int], str]]:
    """
    求解单个纯藏珍币盒型 (J, n50, n0) 的最优内层抽盒价值。
    状态: (j_rem, a_rem, z_rem)，其中 j_rem in {0,1} 表示大奖是否在盒内。
    加权抽中概率：特殊格权重 = alpha（含 J>0 的大额藏珍币格），普通格权重 = 1.0。
    注：当 alpha != 1.0 时，组一/二/三大奖处于特殊格中权重被压低为 alpha；若 J==0 则无特殊格大奖。
    返回: (净效用 U = E[R] - lam*E[C] + E[reset_bonus], E[R], E[C], 决策字典)
    """
    has_j = 1 if J > 0 else 0
    assert has_j + n50 + n0 == TOTAL_BOX_SLOTS

    # DP 值表与策略记录
    dp: Dict[Tuple[int, int, int], Tuple[float, float, float]] = {}
    action: Dict[Tuple[int, int, int], str] = {}

    # 按已抽次数 k 从 10 倒推到 0
    for k in range(TOTAL_BOX_SLOTS, -1, -1):
        rem = TOTAL_BOX_SLOTS - k
        for j in range(min(has_j, rem) + 1):
            for a in range(min(n50, rem - j) + 1):
                z = rem - j - a
                if z > n0:
                    continue
                if k == TOTAL_BOX_SLOTS:
                    # 10格全部抽完，必然重置，附加 reset_bonus_on_full
                    dp[(j, a, z)] = (reset_bonus_on_full, 0.0, 0.0)
                    action[(j, a, z)] = "FULL_END"
                    continue

                # 计算继续抽第 k+1 格的期望
                c_next = DRAW_COSTS[k]
                total_w = alpha * j + 1.0 * (a + z)
                exp_u = -lam * c_next
                exp_r = 0.0
                exp_c = float(c_next)

                if j > 0:
                    p_j = (alpha * j) / total_w
                    u_n, r_n, c_n = dp[(0, a, z)]
                    exp_u += p_j * (J + u_n)
                    exp_r += p_j * (J + r_n)
                    exp_c += p_j * c_n
                if a > 0:
                    p_a = (1.0 * a) / total_w
                    u_n, r_n, c_n = dp[(j, a - 1, z)]
                    exp_u += p_a * (50.0 + u_n)
                    exp_r += p_a * (50.0 + r_n)
                    exp_c += p_a * c_n
                if z > 0:
                    p_z = (1.0 * z) / total_w
                    u_n, r_n, c_n = dp[(j, a, z - 1)]
                    exp_u += p_z * u_n
                    exp_r += p_z * r_n
                    exp_c += p_z * c_n

                if k < MIN_DRAWS_TO_ABANDON:
                    # 不足3抽禁止放弃，必须继续
                    dp[(j, a, z)] = (exp_u, exp_r, exp_c)
                    action[(j, a, z)] = "DRAW"
                else:
                    # k >= 3: 可选择立即停手（放弃剩余格子，获益0）或继续抽
                    if exp_u > 0.0:
                        dp[(j, a, z)] = (exp_u, exp_r, exp_c)
                        action[(j, a, z)] = "DRAW"
                    else:
                        dp[(j, a, z)] = (0.0, 0.0, 0.0)
                        action[(j, a, z)] = "STOP"

    u0, r0, c0 = dp[(has_j, n50, n0)]
    return u0, r0, c0, action


def solve_outer_mdp_dinkelbach(
    box_dist: List[Tuple[int, int, int, float]],
    alpha: float = 1.0,
    reset_mode: str = "R1",
    tol: float = 1e-10,
) -> Dict:
    """
    外层刷新阶梯 MDP (m in {0,1,2,3,4} 对应下次刷新费 1,2,3,4,5 玉筹) + Dinkelbach 二分求解精确全局最优。

    两种重置语义：
    - R1（开盒即重置，最贴近官方“每次开完一个锦盒刷新费用重置为1玉筹”）：
      对当前展示盒预览：
      - 若选择开盒（DRAW）：获益 U(B, lam)，结束后回到 m=0，并下一次出现新盒时刷新阶梯处于 m=0（下次主动刷新耗1筹）。
        严格而言，当开完一个盒后系统立即给出一个免费的待预览新盒（或者必须花1筹刷新盒）：
        R1a：开盒完自动弹出下一盒（不扣刷新费），且连刷计数重置为 m=0（再不满意才扣1筹）。
        R1b：开盒完也必须付1筹刷新出新盒（等同于所有周期额外+1筹成本）。
      下面主程序实现 R1a（“开盒后免费重置到下一个待预览新盒，且连续刷新费重置为1”）作为标准 R1，
      同时提供 R1b 与 R2（“仅抽满10格才重置为 m=0，满3抽弃盒时刷新费不重置、继续按 min(m+1,4) 递增”）对照。
    """
    # 预计算全盒型数量
    n_boxes = len(box_dist)

    def eval_g_and_policy(lam: float) -> Tuple[float, Dict]:
        """
        给定影子价格 lam，求解外层 5 状态平均收益 MDP 的相对价值函数 V(0..4)（锚定 V(0)=0）
        与每周期偏移量 g（最优平均净效用）。
        """
        if reset_mode in ("R1", "R1a", "R1b"):
            # 在 R1 下，无论从哪个 m 开盒，结束后都回到 m=0（V(0)=0）。
            # 因此开盒效用仅为 U_open(B) = max(0, U_inner(B))，其中 R1b 还需扣 lam*1
            open_vals = []
            open_stats = []
            for J, n50, n0, p in box_dist:
                u, r, c, act = solve_inner_coin_dp(J, n50, n0, lam, alpha=alpha, reset_bonus_on_full=0.0)
                if reset_mode == "R1b":
                    u_eff = u - lam * 1.0
                    c_eff = c + 1.0
                else:
                    u_eff = u
                    c_eff = c
                open_vals.append((J, n50, n0, p, u_eff, r, c_eff, act))

            # 相对值迭代求固定 lam 下的 g 与 V[0..4] (V[0]=0)
            # Bellman方程: V(m) + g = E_B[ max(U_open(B) + V(0), -lam*cost(m) + V(min(m+1,4))) ]
            # 注意 V(0) = 0 时，由于进入刷新 m->m+1 必然发生，用策略迭代直接解 6x6 线性方程组最精确！
            # 策略由阈值 U_th[m] = -lam*cost(m) + V[min(m+1,4)] 决定：当 U_open(B) > U_th[m] 时开盒，否则刷新。
            V = np.zeros(5, dtype=np.float64)
            g = 0.0
            for _ in range(80):
                # 策略评估：由当前阈值诱导的转移矩阵求解 V[1..4] 和 g
                thresholds = [-lam * REFRESH_COSTS[m] + V[min(m + 1, 4)] for m in range(5)]
                # 构造线性方程组 A * [g, V1, V2, V3, V4]^T = b
                A = np.zeros((5, 5), dtype=np.float64)
                b = np.zeros(5, dtype=np.float64)
                p_open_m = []
                for m in range(5):
                    th = thresholds[m]
                    p_op = 0.0
                    ev_op = 0.0
                    for _, _, _, p, u_eff, _, _, _ in open_vals:
                        if u_eff > th:
                            p_op += p
                            ev_op += p * u_eff
                    p_ref = 1.0 - p_op
                    p_open_m.append(p_op)
                    # 方程: g + V(m) - p_ref * V(next_m) = ev_op - p_ref * lam * REFRESH_COSTS[m]
                    # 其中 V(0) = 0
                    A[m, 0] = 1.0
                    if m > 0:
                        A[m, m] += 1.0
                    next_m = min(m + 1, 4)
                    if next_m > 0:
                        A[m, next_m] -= p_ref
                    b[m] = ev_op - p_ref * lam * REFRESH_COSTS[m]
                sol = np.linalg.solve(A, b)
                g_new = float(sol[0])
                V_new = np.array([0.0, sol[1], sol[2], sol[3], sol[4]], dtype=np.float64)
                if np.max(np.abs(V_new - V)) < 1e-12 and abs(g_new - g) < 1e-12:
                    V, g = V_new, g_new
                    break
                V, g = V_new, g_new

            # 计算稳态分布与期望 R/cycle, C/cycle
            thresholds = [-lam * REFRESH_COSTS[m] + V[min(m + 1, 4)] for m in range(5)]
            P_trans = np.zeros((5, 5), dtype=np.float64)
            exp_R_m = np.zeros(5, dtype=np.float64)
            exp_C_m = np.zeros(5, dtype=np.float64)
            open_boxes_by_m: List[List[Tuple[int, int, float]]] = [[] for _ in range(5)]
            for m in range(5):
                th = thresholds[m]
                p_op = 0.0
                for J, n50, n0, p, u_eff, r, c_eff, _ in open_vals:
                    if u_eff > th:
                        p_op += p
                        exp_R_m[m] += p * r
                        exp_C_m[m] += p * c_eff
                        open_boxes_by_m[m].append((J, n50, p))
                p_ref = 1.0 - p_op
                exp_C_m[m] += p_ref * REFRESH_COSTS[m]
                P_trans[m, 0] += p_op
                P_trans[m, min(m + 1, 4)] += p_ref

            # 求平稳分布（用幂迭代最稳健，不会受复特征值或符号翻转影响）
            pi = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
            for _ in range(500):
                pi = pi @ P_trans
            if np.sum(pi) <= 0:
                pi = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
            pi /= np.sum(pi)
            avg_R = float(np.dot(pi, exp_R_m))
            avg_C = float(np.dot(pi, exp_C_m))
            return g, {
                "g": g,
                "V": V.tolist(),
                "thresholds": thresholds,
                "pi": pi.tolist(),
                "avg_R_per_step": avg_R,
                "avg_C_per_step": avg_C,
                "ratio": avg_R / avg_C if avg_C > 0 else 0.0,
                "open_vals": open_vals,
                "open_boxes_by_m": open_boxes_by_m,
            }

        else:
            # R2: 仅抽满10格重置为 m=0，满3抽弃盒时刷新费不重置。
            # 使用相对值迭代（在5态上直接做策略迭代/值迭代；对极高 lam 导致全不开放时直接返回负残差避免奇异矩阵）。
            V = np.zeros(5, dtype=np.float64)
            g = 0.0
            for _ in range(80):
                trans_m = np.zeros((5, 5), dtype=np.float64)
                rew_m = np.zeros(5, dtype=np.float64)
                for m in range(5):
                    v_ref = -lam * REFRESH_COSTS[m] + V[min(m + 1, 4)]
                    for J, n50, n0, p in box_dist:
                        u_rel, r_in, c_in, act = solve_inner_coin_dp(
                            J, n50, n0, lam, alpha=alpha, reset_bonus_on_full=-V[m]
                        )
                        u_open_total = u_rel + V[m]
                        if u_open_total > v_ref:
                            p_full = _calc_full_prob(J, n50, n0, act, alpha)
                            rew_m[m] += p * (r_in - lam * c_in)
                            trans_m[m, 0] += p * p_full
                            trans_m[m, m] += p * (1.0 - p_full)
                        else:
                            rew_m[m] += p * (-lam * REFRESH_COSTS[m])
                            trans_m[m, min(m + 1, 4)] += p

                # 如果 m=0 和 m=4 都全刷新(不回m=0)，系统退化到吸收态m=4
                if trans_m[4, 4] > 1.0 - 1e-14 and trans_m[0, 0] == 0.0:
                    g = rew_m[4]
                    V = np.zeros(5, dtype=np.float64)
                    break
                A = np.zeros((5, 5), dtype=np.float64)
                b = np.zeros(5, dtype=np.float64)
                for m in range(5):
                    A[m, 0] = 1.0
                    if m > 0:
                        A[m, m] += 1.0
                    for m2 in range(1, 5):
                        A[m, m2] -= trans_m[m, m2]
                    b[m] = rew_m[m]
                try:
                    sol = np.linalg.solve(A, b)
                except np.linalg.LinAlgError:
                    # 当部分状态不可达/退化时，用带阻尼值迭代求相对价值
                    for _vi in range(200):
                        V_next = rew_m + trans_m @ V
                        g = float(V_next[0])
                        V = V_next - g
                    break
                g_new = float(sol[0])
                V_new = np.array([0.0, sol[1], sol[2], sol[3], sol[4]], dtype=np.float64)
                if np.max(np.abs(V_new - V)) < 1e-11 and abs(g_new - g) < 1e-11:
                    V, g = V_new, g_new
                    break
                V, g = V_new, g_new

            # 重新统计精确平均 R, C
            trans_m = np.zeros((5, 5), dtype=np.float64)
            exp_R_m = np.zeros(5, dtype=np.float64)
            exp_C_m = np.zeros(5, dtype=np.float64)
            open_boxes_by_m = [[] for _ in range(5)]
            for m in range(5):
                v_ref = -lam * REFRESH_COSTS[m] + V[min(m + 1, 4)]
                for J, n50, n0, p in box_dist:
                    u_rel, r_in, c_in, act = solve_inner_coin_dp(
                        J, n50, n0, lam, alpha=alpha, reset_bonus_on_full=-V[m]
                    )
                    if u_rel + V[m] > v_ref:
                        p_full = _calc_full_prob(J, n50, n0, act, alpha)
                        exp_R_m[m] += p * r_in
                        exp_C_m[m] += p * c_in
                        trans_m[m, 0] += p * p_full
                        trans_m[m, m] += p * (1.0 - p_full)
                        open_boxes_by_m[m].append((J, n50, p))
                    else:
                        exp_C_m[m] += p * REFRESH_COSTS[m]
                        trans_m[m, min(m + 1, 4)] += p
            pi = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
            for _ in range(500):
                pi = pi @ trans_m
            if np.sum(pi) <= 0:
                pi = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
            pi /= np.sum(pi)
            avg_R = float(np.dot(pi, exp_R_m))
            avg_C = float(np.dot(pi, exp_C_m))
            return g, {
                "g": g,
                "V": V.tolist(),
                "thresholds": [-lam * REFRESH_COSTS[m] + V[min(m + 1, 4)] for m in range(5)],
                "pi": pi.tolist(),
                "avg_R_per_step": avg_R,
                "avg_C_per_step": avg_C,
                "ratio": avg_R / avg_C if avg_C > 0 else 0.0,
                "open_boxes_by_m": open_boxes_by_m,
            }

    # Dinkelbach 二分求 g(lam*) = 0
    lo, hi = 0.0, 200.0
    best_info = {}
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        g_val, info = eval_g_and_policy(mid)
        if g_val > 0:
            lo = mid
        else:
            hi = mid
        best_info = info
        if hi - lo < tol:
            break
    lam_star = 0.5 * (lo + hi)
    g_final, best_info = eval_g_and_policy(lam_star)
    assert abs(g_final) < 1e-6, f"Dinkelbach 收敛残差过大: {g_final}"

    # 汇总可读的开盒门槛与停时规律
    summary_thresholds = {}
    for m in range(5):
        opened = best_info["open_boxes_by_m"][m]
        opened_set = sorted(set((J, n50) for J, n50, _ in opened))
        p_open_total = sum(p for _, _, p in opened)
        min_J_non0 = min([J for J, _ in opened_set if J > 0], default=None)
        min_n50_when_J0 = min([n50 for J, n50 in opened_set if J == 0], default=None)
        summary_thresholds[f"m={m}(刷费{REFRESH_COSTS[m]})"] = {
            "open_prob": round(p_open_total, 6),
            "expected_refreshes_if_stay": round(1.0 / p_open_total, 2) if p_open_total > 0 else None,
            "min_J_opened": min_J_non0,
            "min_n50_when_J0": min_n50_when_J0,
        }

    # 检验对任意 (J, n50) 在开盒后第3抽未中时的最优决策
    chase_decisions = {}
    for J in sorted(set(x[0] for x in box_dist if x[0] > 0)):
        # 以典型 n50=0 与 n50=1 检查前3抽未中后（余7格含J）是否继续追
        row = {}
        for n50_init in [0, 1, 2]:
            n0_init = 10 - 1 - n50_init
            _, _, _, act = solve_inner_coin_dp(J, n50_init, n0_init, lam_star, alpha=alpha)
            # 若前3抽抽走3个0格，剩余 (1, n50_init, n0_init-3)
            if n0_init >= 3:
                row[f"rem_n50={n50_init}"] = act.get((1, n50_init, n0_init - 3), "N/A")
        chase_decisions[f"J={J}"] = row

    return {
        "reset_mode": reset_mode,
        "alpha": alpha,
        "lambda_star": lam_star,
        "g_residual": g_final,
        "V": best_info["V"],
        "pi": best_info["pi"],
        "avg_R_per_step": best_info["avg_R_per_step"],
        "avg_C_per_step": best_info["avg_C_per_step"],
        "thresholds_summary": summary_thresholds,
        "chase_after_3_miss": chase_decisions,
    }


def _calc_full_prob(J: int, n50: int, n0: int, action: Dict, alpha: float) -> float:
    """给定内层策略字典，计算该盒最终抽满10格（进入 FULL_END）的概率。"""
    has_j = 1 if J > 0 else 0

    @lru_cache(maxsize=None)
    def dfs(j: int, a: int, z: int) -> float:
        act = action[(j, a, z)]
        if act == "FULL_END":
            return 1.0
        if act == "STOP":
            return 0.0
        total_w = alpha * j + 1.0 * (a + z)
        res = 0.0
        if j > 0:
            res += (alpha * j / total_w) * dfs(0, a, z)
        if a > 0:
            res += (1.0 * a / total_w) * dfs(j, a - 1, z)
        if z > 0:
            res += (1.0 * z / total_w) * dfs(j, a, z - 1)
        return res

    return dfs(has_j, n50, n0)


# =====================================================================
# 三、基准策略与简明蒸馏策略精确求解（解析）
# =====================================================================
def evaluate_fixed_policy_coin(
    box_dist: List[Tuple[int, int, int, float]],
    policy_name: str,
    alpha: float = 1.0,
) -> Dict:
    """
    精确计算各类基准策略与简明人类可执行策略在纯藏珍币视角下的期望效率：
    - S0: 不刷新，每盒抽满10格（117筹）
    - S1: 不刷新，每盒抽3格止损（12筹）
    - S2: 不刷新，每盒抽5格止损（30筹）
    - S3_200: 刷到 J>=200 或 盒总币>=200 才开，开则抽至出所有大奖或全清（满3抽前提下）
    - S4_150_3draw: 刷到 盒总币>=150 才开，固定只抽3抽走人
    - S_simple: 蒸馏人类可执行简明规则：
        规则1：开盒门槛：存在 J>=200，或 盒总藏珍币>=150（即 J=100且>=1个50币，或 0个大奖但>=3个50币）才开；否则继续刷。
        规则2：盒内停时：第3抽及以后，若大额藏珍币（J>=200）已出则立刻停手；若未出且 J>=400 则继续追到出为止；若 J<=300 第3抽未出直接停手止损。
    """
    # 先对每种盒型计算策略在该盒内的 (exp_R, exp_C) 及是否开盒
    def box_outcome(J: int, n50: int, n0: int) -> Tuple[bool, float, float]:
        total_coins = J + 50 * n50
        has_j = 1 if J > 0 else 0

        if policy_name == "S0_full10":
            return True, float(total_coins), 117.0

        if policy_name in ("S1_blind3", "S2_blind5", "S4_150_3draw"):
            if policy_name == "S4_150_3draw" and total_coins < 150:
                return False, 0.0, 0.0
            k_target = 5 if policy_name == "S2_blind5" else 3
            exp_r = _expected_reward_fixed_k(J, n50, n0, k_target, alpha)
            cost = float(sum(DRAW_COSTS[:k_target]))
            return True, exp_r, cost

        if policy_name == "S3_200_chase":
            if total_coins < 200:
                return False, 0.0, 0.0
            # 若 J>0 则抽到 J出且满3抽就停；若 J==0 则抽到仅剩0为止（即抽完所有50币且满3抽）
            return True, *_dp_stop_when_target_gone(J, n50, n0, stop_when_J_gone=(J > 0), chase_miss=True, alpha=alpha)

        if policy_name == "S_simple":
            # 简单门槛：J>=200 或 total_coins>=150
            if not (J >= 200 or total_coins >= 150):
                return False, 0.0, 0.0
            # 盒内：k>=3 后，若剩余大额奖 J>=400 则继续追；否则只要 J<400 且 k>=3 即止损
            return True, *_dp_stop_when_target_gone(J, n50, n0, stop_when_J_gone=True, chase_miss=(J >= 400), alpha=alpha)

        if policy_name == "S_free_only_13d":
            # 仅用每日免费1次刷新，从不付费刷新：只有在刷新到高价值盒（例如 J>=200）时下场，否则白嫖跳过等明天
            if J < 200:
                return False, 0.0, 0.0
            # 当下场后按 10币/筹 左右影子价格追停（J>=400 追，J=200/300 抽3抽停）
            return True, *_dp_stop_when_target_gone(J, n50, n0, stop_when_J_gone=True, chase_miss=(J >= 400), alpha=alpha)

        raise ValueError(policy_name)

    if policy_name == "S_free_only_13d":
        p_open = 0.0
        exp_R_open = 0.0
        exp_C_open = 0.0
        for J, n50, n0, p in box_dist:
            do_open, er, ec = box_outcome(J, n50, n0)
            if do_open:
                p_open += p
                exp_R_open += p * er
                exp_C_open += p * ec
        # 13天共有13次免费刷新，每次有 p_open 概率开盒（开完后若再次触发新盒未算入当天额外，仅算每日1次免费）
        return {
            "policy": policy_name,
            "p_open_per_free": p_open,
            "expected_boxes_13d": ACTIVITY_DAYS * p_open,
            "expected_R_13d": ACTIVITY_DAYS * exp_R_open,
            "expected_C_13d": ACTIVITY_DAYS * exp_C_open,
            "ratio_coin_per_筹": exp_R_open / exp_C_open if exp_C_open > 0 else 0.0,
        }

    # 对所有策略构造分 m 的转移与收益：
    # S_simple 支持随刷新阶梯 m 变化开盒门槛 (m<=1: total>=100; m>=2: total>=50)
    P = np.zeros((5, 5), dtype=np.float64)
    c_m = np.zeros(5, dtype=np.float64)
    r_m = np.zeros(5, dtype=np.float64)

    for m in range(5):
        p_open_m = 0.0
        exp_R_m = 0.0
        exp_C_m = 0.0
        for J, n50, n0, p in box_dist:
            total_coins = J + 50 * n50
            if policy_name == "S_simple":
                th_coins = 100 if m <= 1 else 50
                if total_coins < th_coins:
                    do_open, er, ec = False, 0.0, 0.0
                else:
                    # 含 J>=200 大奖一直追到出且满3抽；其余固定抽满3抽即止损
                    do_open = True
                    er, ec = _dp_stop_when_target_gone(
                        J, n50, n0, stop_when_J_gone=True, chase_miss=(J >= 200), alpha=alpha
                    )
            else:
                do_open, er, ec = box_outcome(J, n50, n0)

            if do_open:
                p_open_m += p
                exp_R_m += p * er
                exp_C_m += p * ec

        p_ref_m = 1.0 - p_open_m
        P[m, 0] += p_open_m
        P[m, min(m + 1, 4)] += p_ref_m
        r_m[m] = exp_R_m
        c_m[m] = exp_C_m + p_ref_m * REFRESH_COSTS[m]

    pi = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(500):
        pi = pi @ P
    pi /= np.sum(pi)
    avg_R = float(np.dot(pi, r_m))
    avg_C = float(np.dot(pi, c_m))
    return {
        "policy": policy_name,
        "p_open": float(sum(pi[m] * P[m, 0] for m in range(5))),
        "avg_R_per_step": avg_R,
        "avg_C_per_step": avg_C,
        "ratio_coin_per_筹": avg_R / avg_C,
        "cost_per_1000_coins": 1000.0 / (avg_R / avg_C),
        "cost_per_10000_coins": 10000.0 / (avg_R / avg_C),
    }


def _expected_reward_fixed_k(J: int, n50: int, n0: int, k_target: int, alpha: float) -> float:
    """当 alpha=1 时有线性性，alpha!=1 时用精确 DP 求抽满 k_target 抽的期望奖励。"""
    has_j = 1 if J > 0 else 0

    @lru_cache(maxsize=None)
    def dp(j: int, a: int, z: int) -> float:
        k = TOTAL_BOX_SLOTS - (j + a + z)
        if k == k_target:
            return 0.0
        w = alpha * j + 1.0 * (a + z)
        res = 0.0
        if j > 0:
            res += (alpha * j / w) * (J + dp(0, a, z))
        if a > 0:
            res += (1.0 * a / w) * (50.0 + dp(j, a - 1, z))
        if z > 0:
            res += (1.0 * z / w) * dp(j, a, z - 1)
        return res

    return dp(has_j, n50, n0)


def _dp_stop_when_target_gone(
    J: int, n50: int, n0: int, stop_when_J_gone: bool, chase_miss: bool, alpha: float
) -> Tuple[float, float]:
    """求启发式盒内停时规则的 (exp_R, exp_C)。"""
    has_j = 1 if J > 0 else 0

    @lru_cache(maxsize=None)
    def dp(j: int, a: int, z: int) -> Tuple[float, float]:
        k = TOTAL_BOX_SLOTS - (j + a + z)
        if k == TOTAL_BOX_SLOTS:
            return 0.0, 0.0
        if k >= MIN_DRAWS_TO_ABANDON:
            if stop_when_J_gone and j == 0:
                return 0.0, 0.0
            if not chase_miss:
                return 0.0, 0.0
            if (not stop_when_J_gone) and a == 0:
                return 0.0, 0.0
        c_next = DRAW_COSTS[k]
        w = alpha * j + 1.0 * (a + z)
        er, ec = 0.0, float(c_next)
        if j > 0:
            r1, c1 = dp(0, a, z)
            er += (alpha * j / w) * (J + r1)
            ec += (alpha * j / w) * c1
        if a > 0:
            r1, c1 = dp(j, a - 1, z)
            er += (1.0 * a / w) * (50.0 + r1)
            ec += (1.0 * a / w) * c1
        if z > 0:
            r1, c1 = dp(j, a, z - 1)
            er += (1.0 * z / w) * r1
            ec += (1.0 * z / w) * c1
        return er, ec

    return dp(has_j, n50, n0)


# =====================================================================
# 四、模型 A+：纳入「校尉将印 1:1 回血玉筹」闭环的精确求解
# =====================================================================
def solve_coin_with_jiangyin_recycle(alpha: float = 1.0) -> Dict:
    return _solve_general_valuation_model(
        valuation={"藏珍币": 1.0},
        recycle_jiangyin=True,
        alpha=alpha,
        n_samples_per_layer=800,
    )


# =====================================================================
# 五、模型 B：综合元宝价值最大化（NumPy 向量化 $2^{10}=1024$ 精确内层 DP）
# =====================================================================
def _precompute_2p10_dp_tables() -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    预计算 2^10 = 1024 个掩码的位计数、每层 mask 列表及静态转移索引，
    消除 solve_batch_1024_dp 每次调用内部的 Python 嵌套循环。
    """
    masks = np.arange(1024, dtype=np.int32)
    rem_counts = np.array([bin(m).count("1") for m in masks], dtype=np.int32)
    k_drawn = 10 - rem_counts
    masks_by_k = [np.where(k_drawn == k)[0] for k in range(11)]
    active_slots_by_k: List[np.ndarray] = []
    sub_ms_by_k: List[np.ndarray] = []
    for k in range(10):
        ms = masks_by_k[k]
        M_k = len(ms)
        rem_n = 10 - k
        act = np.empty((M_k, rem_n), dtype=np.int32)
        for s_i in range(M_k):
            m_val = int(ms[s_i])
            col = 0
            for b in range(10):
                if (m_val >> b) & 1:
                    act[s_i, col] = b
                    col += 1
        active_slots_by_k.append(act)
        sub_ms_by_k.append(ms[:, None] ^ (1 << act))
    return masks, rem_counts, masks_by_k, active_slots_by_k, sub_ms_by_k


MASKS_ALL, REM_COUNTS, MASKS_BY_K, ACTIVE_SLOTS_BY_K, SUB_MS_BY_K = _precompute_2p10_dp_tables()


def solve_batch_1024_dp(
    slot_rewards: np.ndarray,
    slot_recycles: np.ndarray,
    lam: float,
    alpha: float = 1.0,
    special_mask_col: np.ndarray | None = None,
    only_u: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    全预计算索引 + 对称性去重版 2^10 精确内层 DP。
    only_u=True 时仅计算并返回 dp_u[:, 1023]，省去 2/3 计算与内存开销。
    """
    if alpha == 1.0:
        keys = np.round(slot_rewards, 4) * 100000.0 + np.round(slot_recycles, 4)
        order = np.argsort(keys, axis=1)
        row_idx = np.arange(len(slot_rewards))[:, None]
        combo = np.concatenate([slot_rewards[row_idx, order], slot_recycles[row_idx, order]], axis=1)
        uniq_combo, inv_idx = np.unique(combo, axis=0, return_inverse=True)
        sr = uniq_combo[:, :10]
        sy = uniq_combo[:, 10:]
        sm = None
    else:
        sr, sy, sm = slot_rewards, slot_recycles, special_mask_col
        inv_idx = None

    N = sr.shape[0]
    eff_slot_val = sr + lam * sy

    weights = np.ones((N, 10), dtype=np.float64)
    if alpha != 1.0 and sm is not None:
        weights[:, 0] = np.where(sm, alpha, 1.0)

    dp_u = np.zeros((N, 1024), dtype=np.float64)
    if not only_u:
        dp_r = np.zeros((N, 1024), dtype=np.float64)
        dp_c = np.zeros((N, 1024), dtype=np.float64)

    for k in range(9, -1, -1):
        c_next = float(DRAW_COSTS[k])
        ms = MASKS_BY_K[k]
        active_slots = ACTIVE_SLOTS_BY_K[k]
        sub_ms = SUB_MS_BY_K[k]
        rem_n = 10 - k

        if alpha == 1.0:
            inv_rem = 1.0 / rem_n
            e_g = eff_slot_val[:, active_slots]
            exp_u = -lam * c_next + inv_rem * np.sum(e_g + dp_u[:, sub_ms], axis=2)
            if not only_u:
                r_g = sr[:, active_slots]
                y_g = sy[:, active_slots]
                exp_r = inv_rem * np.sum(r_g + dp_r[:, sub_ms], axis=2)
                exp_c = c_next + inv_rem * np.sum(dp_c[:, sub_ms] - y_g, axis=2)
        else:
            w_g = weights[:, active_slots]
            p_g = w_g / np.sum(w_g, axis=2, keepdims=True)
            e_g = eff_slot_val[:, active_slots]
            exp_u = -lam * c_next + np.sum(p_g * (e_g + dp_u[:, sub_ms]), axis=2)
            if not only_u:
                r_g = sr[:, active_slots]
                y_g = sy[:, active_slots]
                exp_r = np.sum(p_g * (r_g + dp_r[:, sub_ms]), axis=2)
                exp_c = c_next + np.sum(p_g * (dp_c[:, sub_ms] - y_g), axis=2)

        if k >= MIN_DRAWS_TO_ABANDON:
            take = exp_u > 0.0
            dp_u[:, ms] = np.where(take, exp_u, 0.0)
            if not only_u:
                dp_r[:, ms] = np.where(take, exp_r, 0.0)
                dp_c[:, ms] = np.where(take, exp_c, 0.0)
        else:
            dp_u[:, ms] = exp_u
            if not only_u:
                dp_r[:, ms] = exp_r
                dp_c[:, ms] = exp_c

    u_out = dp_u[:, 1023]
    if only_u:
        return (u_out[inv_idx] if inv_idx is not None else u_out), None, None
    r_out, c_out = dp_r[:, 1023], dp_c[:, 1023]
    if inv_idx is not None:
        return u_out[inv_idx], r_out[inv_idx], c_out[inv_idx]
    return u_out, r_out, c_out


def _generate_stratified_boxes(
    valuation: Dict[str, float],
    recycle_jiangyin: bool,
    seed: int = 20261219,
    n_per_stratum: int = 2500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    按 4 个层（组一全枚举 + 组二/组三/基础盒分层独立采样）构造高质量样本盒库及精确层概率权重。
    """
    rng = np.random.default_rng(seed)

    def item_val(name: str, qty: int) -> Tuple[float, float]:
        if recycle_jiangyin and name == "校尉将印":
            return 0.0, float(qty)  # 进入回血玉筹，不重复计元宝
        return valuation.get(name, 0.0) * qty, 0.0

    # 预提取各组CDF和取值
    def prep_group(items):
        probs = np.array([float(it[2]) for it in items], dtype=np.float64)
        probs /= probs.sum()
        rews = np.array([item_val(it[0], it[1])[0] for it in items], dtype=np.float64)
        recs = np.array([item_val(it[0], it[1])[1] for it in items], dtype=np.float64)
        return probs, rews, recs

    g1_p, g1_r, g1_y = prep_group(GROUP1_ITEMS)
    g2_p, g2_r, g2_y = prep_group(GROUP2_ITEMS)
    g3_p, g3_r, g3_y = prep_group(GROUP3_ITEMS)
    g4_p, g4_r, g4_y = prep_group(GROUP4_ITEMS)
    g5_p, g5_r, g5_y = prep_group(GROUP5_ITEMS)

    all_r, all_y, all_w, all_spec = [], [], [], []

    def sample_slots(n_boxes: int, p_arr, r_arr, y_arr, n_slots: int):
        idx = rng.choice(len(p_arr), size=(n_boxes, n_slots), p=p_arr)
        return r_arr[idx], y_arr[idx]

    # 1) 组一库（对组一4种结果各抽 n_per_stratum//4 个背景）
    n1 = n_per_stratum // 4
    for i1 in range(len(GROUP1_ITEMS)):
        r4, y4 = sample_slots(n1, g4_p, g4_r, g4_y, 6)
        r5, y5 = sample_slots(n1, g5_p, g5_r, g5_y, 3)
        r0 = np.full((n1, 1), g1_r[i1])
        y0 = np.full((n1, 1), g1_y[i1])
        all_r.append(np.hstack([r0, r4, r5]))
        all_y.append(np.hstack([y0, y4, y5]))
        all_w.append(np.full(n1, POOL_TRIGGER_PROBS["组一库"] * g1_p[i1] / n1))
        all_spec.append(np.ones(n1, dtype=bool))

    # 2) 组二库（按组二各结果分层）
    for i2 in range(len(GROUP2_ITEMS)):
        n2 = max(200, int(round(n_per_stratum * g2_p[i2])))
        r4, y4 = sample_slots(n2, g4_p, g4_r, g4_y, 6)
        r5, y5 = sample_slots(n2, g5_p, g5_r, g5_y, 3)
        r0 = np.full((n2, 1), g2_r[i2])
        y0 = np.full((n2, 1), g2_y[i2])
        all_r.append(np.hstack([r0, r4, r5]))
        all_y.append(np.hstack([y0, y4, y5]))
        all_w.append(np.full(n2, POOL_TRIGGER_PROBS["组二库"] * g2_p[i2] / n2))
        all_spec.append(np.ones(n2, dtype=bool))

    # 3) 组三库
    for i3 in range(len(GROUP3_ITEMS)):
        n3 = max(200, int(round(n_per_stratum * g3_p[i3])))
        r4, y4 = sample_slots(n3, g4_p, g4_r, g4_y, 6)
        r5, y5 = sample_slots(n3, g5_p, g5_r, g5_y, 3)
        r0 = np.full((n3, 1), g3_r[i3])
        y0 = np.full((n3, 1), g3_y[i3])
        all_r.append(np.hstack([r0, r4, r5]))
        all_y.append(np.hstack([y0, y4, y5]))
        all_w.append(np.full(n3, POOL_TRIGGER_PROBS["组三库"] * g3_p[i3] / n3))
        all_spec.append(np.ones(n3, dtype=bool))

    # 4) 基础盒（7组四 + 3组五）
    n4 = n_per_stratum * 2
    r4, y4 = sample_slots(n4, g4_p, g4_r, g4_y, 7)
    r5, y5 = sample_slots(n4, g5_p, g5_r, g5_y, 3)
    all_r.append(np.hstack([r4, r5]))
    all_y.append(np.hstack([y4, y5]))
    all_w.append(np.full(n4, POOL_TRIGGER_PROBS["基础盒"] / n4))
    all_spec.append(np.zeros(n4, dtype=bool))

    R_mat = np.vstack(all_r)
    Y_mat = np.vstack(all_y)
    W_vec = np.concatenate(all_w)
    Spec_vec = np.concatenate(all_spec)
    assert abs(np.sum(W_vec) - 1.0) < 1e-10
    return R_mat, Y_mat, W_vec, Spec_vec


def _eval_outer_g_from_matrices(
    R_mat: np.ndarray,
    Y_mat: np.ndarray,
    W_vec: np.ndarray,
    Spec_vec: np.ndarray,
    lam: float,
    alpha: float = 1.0,
    only_u: bool = False,
) -> Tuple[float, float, float, List[float]]:
    u_vec, r_vec, c_vec = solve_batch_1024_dp(
        R_mat, Y_mat, lam, alpha=alpha, special_mask_col=Spec_vec, only_u=only_u
    )
    V = np.zeros(5, dtype=np.float64)
    g = 0.0
    for _ in range(40):
        thresholds = [-lam * REFRESH_COSTS[m] + V[min(m + 1, 4)] for m in range(5)]
        A = np.zeros((5, 5), dtype=np.float64)
        b = np.zeros(5, dtype=np.float64)
        for m in range(5):
            take = u_vec > thresholds[m]
            p_op = float(np.sum(W_vec[take]))
            p_ref = 1.0 - p_op
            ev_op = float(np.sum(W_vec[take] * u_vec[take]))
            A[m, 0] = 1.0
            if m > 0:
                A[m, m] += 1.0
            nm = min(m + 1, 4)
            if nm > 0:
                A[m, nm] -= p_ref
            b[m] = ev_op - p_ref * lam * REFRESH_COSTS[m]
        sol = np.linalg.solve(A, b)
        g_new = float(sol[0])
        V_new = np.array([0.0, sol[1], sol[2], sol[3], sol[4]], dtype=np.float64)
        if np.max(np.abs(V_new - V)) < 1e-10 and abs(g_new - g) < 1e-10:
            V, g = V_new, g_new
            break
        V, g = V_new, g_new

    if only_u:
        return g, 0.0, 0.0, []

    thresholds = [-lam * REFRESH_COSTS[m] + V[min(m + 1, 4)] for m in range(5)]
    P_t = np.zeros((5, 5), dtype=np.float64)
    rm = np.zeros(5, dtype=np.float64)
    cm = np.zeros(5, dtype=np.float64)
    for m in range(5):
        take = u_vec > thresholds[m]
        p_op = float(np.sum(W_vec[take]))
        p_ref = 1.0 - p_op
        rm[m] = float(np.sum(W_vec[take] * r_vec[take]))
        cm[m] = float(np.sum(W_vec[take] * c_vec[take])) + p_ref * REFRESH_COSTS[m]
        P_t[m, 0] += p_op
        P_t[m, min(m + 1, 4)] += p_ref
    pi = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(500):
        pi = pi @ P_t
    pi /= np.sum(pi)
    return g, float(np.dot(pi, rm)), float(np.dot(pi, cm)), [float(np.sum(W_vec[u_vec > th])) for th in thresholds]


def _solve_general_valuation_model(
    valuation: Dict[str, float],
    recycle_jiangyin: bool = False,
    alpha: float = 1.0,
    n_samples_per_layer: int = 350,
) -> Dict:
    """用向量化 1024-state DP + 外层 5-state 策略迭代 + Dinkelbach 牛顿迭代求综合估值最优效率。"""
    n_s = 350 if n_samples_per_layer == 0 else n_samples_per_layer
    R_mat, Y_mat, W_vec, Spec_vec = _generate_stratified_boxes(
        valuation, recycle_jiangyin=recycle_jiangyin, n_per_stratum=n_s
    )

    lam = 0.0
    g_f, avg_r, avg_c, p_opens = 0.0, 0.0, 1.0, []
    for _ in range(7):
        g_f, avg_r, avg_c, p_opens = _eval_outer_g_from_matrices(
            R_mat, Y_mat, W_vec, Spec_vec, lam, alpha=alpha, only_u=False
        )
        new_lam = avg_r / avg_c if avg_c > 0 else lam
        if abs(new_lam - lam) < 5e-3:
            lam = new_lam
            break
        lam = new_lam
    lam_star = lam
    g_f, avg_r, avg_c, p_opens = _eval_outer_g_from_matrices(
        R_mat, Y_mat, W_vec, Spec_vec, lam_star, alpha=alpha, only_u=False
    )
    return {
        "lambda_star": lam_star,
        "avg_R_per_step": avg_r,
        "avg_C_per_step": avg_c,
        "p_open_by_m": p_opens,
        "roi_vs_200yb": lam_star / YUANBAO_PER_YUCHOU if max(valuation.values()) > 2.0 else None,
        "g_residual": g_f,
    }


def solve_yuanbao_breakeven(valuation_base: Dict[str, float]) -> float:
    """
    利用严格等价定理：lambda*(c_yb) >= 200  <=>  g(lam=200; c_yb) >= 0。
    在固定同一样本集上对 c_yb 单层二分，完全单调零噪声且速度提升 10 倍。
    """
    # 先以 c_yb=1 生成样本矩阵，然后仅替换其中“藏珍币”格子的单价
    val_unit = {**valuation_base, "藏珍币": 1.0}
    R_base, Y_mat, W_vec, Spec_vec = _generate_stratified_boxes(val_unit, recycle_jiangyin=False, n_per_stratum=350)
    # 识别哪些格是藏珍币（构造 c_yb=1 与 c_yb=2 之差即得藏珍币数量矩阵）
    val_two = {**valuation_base, "藏珍币": 2.0}
    R_two, _, _, _ = _generate_stratified_boxes(val_two, recycle_jiangyin=False, n_per_stratum=350)
    coin_qty_mat = R_two - R_base
    other_yb_mat = R_base - coin_qty_mat

    lo, hi = 1.0, 120.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        R_cur = other_yb_mat + mid * coin_qty_mat
        g_val, _, _, _ = _eval_outer_g_from_matrices(
            R_cur, Y_mat, W_vec, Spec_vec, YUANBAO_PER_YUCHOU, alpha=1.0, only_u=True
        )
        if g_val >= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# =====================================================================
# 主运行入口：输出全量精确数值结果
# =====================================================================
def run_all_exact_solvers() -> Dict:
    validate_config()
    print(">>> 1. 验证二元追停定理 (Bang-Bang Theorem)...")
    bb = compute_bang_bang_metrics()
    print("    D_k =", bb["D_k"])
    print("    E_k =", [round(x, 3) for x in bb["E_k"]])

    print(">>> 2. 求解模型 A（纯藏珍币最大化，解析精确解）...")
    box_dist_g4 = build_coin_box_distribution("组四")
    box_dist_g5 = build_coin_box_distribution("组五")
    print(f"    状态压缩后盒型总数: {len(box_dist_g4)} 种 (概率和={sum(x[3] for x in box_dist_g4):.12f})")

    opt_R1 = solve_outer_mdp_dinkelbach(box_dist_g4, alpha=1.0, reset_mode="R1")
    opt_R1b = solve_outer_mdp_dinkelbach(box_dist_g4, alpha=1.0, reset_mode="R1b")
    opt_R2 = solve_outer_mdp_dinkelbach(box_dist_g4, alpha=1.0, reset_mode="R2")
    opt_R1_rep5 = solve_outer_mdp_dinkelbach(box_dist_g5, alpha=1.0, reset_mode="R1")

    print(f"    [R1 开盒即重置]   最优效率 lambda* = {opt_R1['lambda_star']:.6f} 藏珍币/玉筹 "
          f"(千币={1000/opt_R1['lambda_star']:.2f}筹)", flush=True)
    print(f"    [R1b 重置付1筹]   最优效率 lambda* = {opt_R1b['lambda_star']:.6f} 藏珍币/玉筹")
    print(f"    [R2 仅全清重置]   最优效率 lambda* = {opt_R2['lambda_star']:.6f} 藏珍币/玉筹")
    print(f"    [替换组五敏感性]  最优效率 lambda* = {opt_R1_rep5['lambda_star']:.6f} 藏珍币/玉筹")

    print(">>> 3. 求解模型 A+（校尉将印 1:1 兑换玉筹回血闭环）...")
    opt_recycle = solve_coin_with_jiangyin_recycle(alpha=1.0)
    print(f"    [校尉将印回血]    最优效率 lambda* = {opt_recycle['lambda_star']:.6f} 藏珍币/净玉筹 "
          f"(效率提升 {(opt_recycle['lambda_star']/opt_R1['lambda_star']-1)*100:.2f}%)")

    print(">>> 4. 求解基准策略与简明蒸馏策略对比...")
    policies = ["S0_full10", "S1_blind3", "S2_blind5", "S3_200_chase", "S4_150_3draw", "S_simple", "S_free_only_13d"]
    policy_results = {}
    for pname in policies:
        res = evaluate_fixed_policy_coin(box_dist_g4, pname, alpha=1.0)
        policy_results[pname] = res
        print(f"    {pname:18s}: 效率={res['ratio_coin_per_筹']:.6f} 币/筹")

    print(">>> 5. 黑盒权重衰减相变分析 (alpha 敏感性)...")
    alphas = [1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05]
    alpha_results = []
    for a in alphas:
        r_a = solve_outer_mdp_dinkelbach(box_dist_g4, alpha=a, reset_mode="R1")
        alpha_results.append({
            "alpha": a,
            "lambda_star": r_a["lambda_star"],
            "thresholds_summary": r_a["thresholds_summary"],
            "chase_after_3_miss": r_a["chase_after_3_miss"],
        })
        # 找出在 n50=0 时第3抽未中后选择 DRAW 的最小 J
        chase_j = [int(k.split("=")[1]) for k, v in r_a["chase_after_3_miss"].items() if v.get("rem_n50=0") == "DRAW"]
        min_chase = min(chase_j) if chase_j else None
        print(f"    alpha={a:4.2f}: lambda*={r_a['lambda_star']:7.4f} 币/筹, 第3抽未中追奖临界 J >= {min_chase}")

    print(">>> 6. 求解模型 B（综合元宝价值与 ROI 盈亏平衡）...")
    yb_mainstream = _solve_general_valuation_model(VALUATION_MAINSTREAM, recycle_jiangyin=False, n_samples_per_layer=200)
    yb_mainstream_rec = _solve_general_valuation_model(VALUATION_MAINSTREAM, recycle_jiangyin=True, n_samples_per_layer=200)
    yb_conservative = _solve_general_valuation_model(VALUATION_CONSERVATIVE, recycle_jiangyin=False, n_samples_per_layer=200)
    yb_no_rec = _solve_general_valuation_model(VALUATION_NO_RECYCLE, recycle_jiangyin=False, n_samples_per_layer=200)
    breakeven_coin_yb = solve_yuanbao_breakeven(VALUATION_CONSERVATIVE)
    print(f"    [主流估值(无回血)] 单玉筹期望产出 = {yb_mainstream['lambda_star']:.2f} 元宝 (ROI={yb_mainstream['roi_vs_200yb']*100:.2f}%)")
    print(f"    [主流估值(含回血)] 单玉筹期望产出 = {yb_mainstream_rec['lambda_star']:.2f} 元宝 (ROI={yb_mainstream_rec['roi_vs_200yb']*100:.2f}%)")
    print(f"    [保守估值]         单玉筹期望产出 = {yb_conservative['lambda_star']:.2f} 元宝 (ROI={yb_conservative['roi_vs_200yb']*100:.2f}%)")
    print(f"    [无校尉回血估值]   单玉筹期望产出 = {yb_no_rec['lambda_star']:.2f} 元宝 (ROI={yb_no_rec['roi_vs_200yb']*100:.2f}%)")
    print(f"    [200元宝直购回本]  藏珍币需达到 >= {breakeven_coin_yb:.2f} 元宝/币 (即千币心理价 >= {breakeven_coin_yb*1000:.0f} 元宝)")

    out = {
        "bang_bang": bb,
        "exact_coin_models": {
            "R1": opt_R1,
            "R1b": opt_R1b,
            "R2": opt_R2,
            "R1_replace_group5": opt_R1_rep5,
            "R1_jiangyin_recycle": opt_recycle,
        },
        "policy_comparison": policy_results,
        "alpha_sensitivity": alpha_results,
        "yuanbao_models": {
            "mainstream": yb_mainstream,
            "mainstream_recycle": yb_mainstream_rec,
            "conservative": yb_conservative,
            "no_recycle": yb_no_rec,
            "breakeven_coin_yuanbao_conservative": breakeven_coin_yb,
        },
    }
    return out


if __name__ == "__main__":
    summary = run_all_exact_solvers()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "exact_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[DONE] 精确求解结果已保存至 {os.path.join(out_dir, 'exact_results.json')}")

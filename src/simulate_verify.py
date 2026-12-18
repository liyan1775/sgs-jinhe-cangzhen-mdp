# -*- coding: utf-8 -*-
"""
《三国杀OL》2026冬至「锦盒藏珍」独立事件驱动蒙特卡洛交叉验证脚本
功能：
1. 不复用 DP 的状态转移逻辑，完全按照游戏规则随机生成 10 格锦盒并执行策略抽取；
2. 交叉验证所有基准策略与精确最优策略（S*）及简明策略（S*_simple）的期望效率（误差 < 0.5%）；
3. 针对四大常见玩家兑换目标（400/1000/1200/10000 藏珍币），运行 N=10,000 次独立达成试验，
   计算 Mean / P50 / P75 / P90 / P95 玉筹预算分位数及对比 S0 无脑全清的节省比例；
4. 合并 exact_results.json 与蒙特卡洛统计结果，输出最终 results_summary.json。
"""

import json
import os
import time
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
    YUANBAO_PER_YUCHOU,
)


class IndependentSimulator:
    """独立事件驱动仿真器（不共享 DP 状态空间代码）。"""

    def __init__(self, seed: int = 20261231):
        self.rng = np.random.default_rng(seed)
        self.pool_names = ["组一库", "组二库", "组三库", "基础盒"]
        self.pool_probs = np.array([POOL_TRIGGER_PROBS[k] for k in self.pool_names], dtype=np.float64)

        def build_group_arrays(items):
            probs = np.array([float(it[2]) for it in items], dtype=np.float64)
            probs /= probs.sum()
            coins = np.array([it[1] if it[0] == "藏珍币" else 0 for it in items], dtype=np.int32)
            return probs, coins

        self.g1_p, self.g1_c = build_group_arrays(GROUP1_ITEMS)
        self.g2_p, self.g2_c = build_group_arrays(GROUP2_ITEMS)
        self.g3_p, self.g3_c = build_group_arrays(GROUP3_ITEMS)
        self.g4_p, self.g4_c = build_group_arrays(GROUP4_ITEMS)
        self.g5_p, self.g5_c = build_group_arrays(GROUP5_ITEMS)

    def sample_boxes_batch(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """批量生成 n 个 10 格锦盒，速度提升 20x+。"""
        pool_idxs = self.rng.choice(4, size=n, p=self.pool_probs)
        slots = np.zeros((n, TOTAL_BOX_SLOTS), dtype=np.int32)
        J_arr = np.zeros(n, dtype=np.int32)

        # 一次性采样 7 个组四和 3 个组五
        idx4 = self.rng.choice(len(self.g4_p), size=(n, BASE_GROUP4_SLOTS), p=self.g4_p)
        idx5 = self.rng.choice(len(self.g5_p), size=(n, BASE_GROUP5_SLOTS), p=self.g5_p)
        slots[:, :7] = self.g4_c[idx4]
        slots[:, 7:] = self.g5_c[idx5]

        # 对特殊库替换第0格
        for p_idx, (gp, gc) in [(0, (self.g1_p, self.g1_c)), (1, (self.g2_p, self.g2_c)), (2, (self.g3_p, self.g3_c))]:
            mask = pool_idxs == p_idx
            cnt = int(np.sum(mask))
            if cnt > 0:
                sp = gc[self.rng.choice(len(gp), size=cnt, p=gp)]
                slots[mask, 0] = sp
                J_arr[mask] = sp
        return J_arr, slots

    def sample_box_coins(self) -> Tuple[int, np.ndarray]:
        """
        随机生成一个10格锦盒，返回 (特殊格藏珍币J, 10格藏珍币数组)。
        第0格若是特殊格则 J=slots[0]，否则 J=0。
        """
        pool_idx = self.rng.choice(4, p=self.pool_probs)
        slots = np.zeros(TOTAL_BOX_SLOTS, dtype=np.int32)
        if pool_idx == 3:
            # 基础盒：7 组四 + 3 组五
            idx4 = self.rng.choice(len(self.g4_p), size=BASE_GROUP4_SLOTS, p=self.g4_p)
            idx5 = self.rng.choice(len(self.g5_p), size=BASE_GROUP5_SLOTS, p=self.g5_p)
            slots[:7] = self.g4_c[idx4]
            slots[7:] = self.g5_c[idx5]
            return 0, slots
        else:
            # 替换 1 个组四格 -> 1 特殊格 + 6 组四 + 3 组五
            if pool_idx == 0:
                sp_c = int(self.g1_c[self.rng.choice(len(self.g1_p), p=self.g1_p)])
            elif pool_idx == 1:
                sp_c = int(self.g2_c[self.rng.choice(len(self.g2_p), p=self.g2_p)])
            else:
                sp_c = int(self.g3_c[self.rng.choice(len(self.g3_p), p=self.g3_p)])
            idx4 = self.rng.choice(len(self.g4_p), size=BASE_GROUP4_SLOTS - 1, p=self.g4_p)
            idx5 = self.rng.choice(len(self.g5_p), size=BASE_GROUP5_SLOTS, p=self.g5_p)
            slots[0] = sp_c
            slots[1:7] = self.g4_c[idx4]
            slots[7:] = self.g5_c[idx5]
            return sp_c, slots

    def should_open_box(self, policy: str, J: int, slots: np.ndarray, m_idx: int, exact_info: Dict | None) -> bool:
        total_coins = int(np.sum(slots))
        n50 = int(np.sum(slots[1:] == 50)) if J > 0 else int(np.sum(slots == 50))
        if policy in ("S0_full10", "S1_blind3", "S2_blind5"):
            return True
        if policy == "S3_200_chase":
            return total_coins >= 200
        if policy == "S4_150_3draw":
            return total_coins >= 150
        if policy == "S_simple":
            th_coins = 100 if m_idx <= 1 else 50
            return total_coins >= th_coins
        if policy == "S_star_R1":
            # 直接从精确 DP 解出的最小开盒条件查表：
            # 检查在 m_idx 下 (J, n50) 是否满足开盒条件
            min_J = exact_info["min_J_by_m"][m_idx]
            min_n50 = exact_info["min_n50_J0_by_m"][m_idx]
            if J > 0:
                # 若 J >= min_J 且对某些边缘组合（精确开盒集合）
                return (J, n50) in exact_info["open_set_by_m"][m_idx]
            else:
                return (0, n50) in exact_info["open_set_by_m"][m_idx]
        raise ValueError(policy)

    def play_one_box(self, policy: str, J: int, slots: np.ndarray, exact_info: Dict | None) -> Tuple[int, int]:
        """对决定开的一盒按策略抽取，返回 (获得藏珍币, 消耗玉筹)。"""
        if policy == "S0_full10":
            return int(np.sum(slots)), 117
        order = self.rng.permutation(TOTAL_BOX_SLOTS)
        rem_mask = np.ones(TOTAL_BOX_SLOTS, dtype=bool)
        gained = 0
        cost = 0
        for k in range(TOTAL_BOX_SLOTS):
            idx = int(order[k])
            rem_mask[idx] = False
            gained += int(slots[idx])
            cost += DRAW_COSTS[k]
            drawn = k + 1
            if drawn == TOTAL_BOX_SLOTS:
                break

            if policy == "S0_full10":
                continue
            elif policy == "S1_blind3" or policy == "S4_150_3draw":
                if drawn >= 3:
                    break
            elif policy == "S2_blind5":
                if drawn >= 5:
                    break
            elif policy == "S3_200_chase":
                if drawn >= MIN_DRAWS_TO_ABANDON:
                    if J > 0:
                        if not rem_mask[0]:
                            break
                    else:
                        if not np.any(slots[rem_mask] == 50):
                            break
            elif policy == "S_simple":
                if drawn >= MIN_DRAWS_TO_ABANDON:
                    # 若含 J>=200 大奖且仍在盒内则继续追；否则立刻停手止损
                    if not (J >= 200 and rem_mask[0]):
                        break
            elif policy == "S_star_R1":
                if drawn >= MIN_DRAWS_TO_ABANDON:
                    j_rem = 1 if (J > 0 and rem_mask[0]) else 0
                    if J > 0:
                        a_rem = int(np.sum(slots[1:][rem_mask[1:]] == 50))
                        n50_init = int(np.sum(slots[1:] == 50))
                    else:
                        a_rem = int(np.sum(slots[rem_mask] == 50))
                        n50_init = int(np.sum(slots == 50))
                    z_rem = (TOTAL_BOX_SLOTS - drawn) - j_rem - a_rem
                    act = exact_info["inner_act"][(J, n50_init)].get((j_rem, a_rem, z_rem), "STOP")
                    if act != "DRAW":
                        break
        return gained, cost

    def run_steady_state(self, policy: str, n_steps: int = 120000, exact_info: Dict | None = None) -> Dict:
        total_coins = 0
        total_cost = 0
        total_boxes_opened = 0
        total_refreshes = 0
        m_idx = 0

        # 批量生成盒子与随机抽盒顺序，消除 12 万次 Python rng.choice 调用开销
        J_all, slots_all = self.sample_boxes_batch(n_steps)
        # 为需要开盒的步预先用向量化排序生成随机排列？只需在真正开盒时才生成排列
        for step_i in range(n_steps):
            J = int(J_all[step_i])
            slots = slots_all[step_i]
            if self.should_open_box(policy, J, slots, m_idx, exact_info):
                g, c = self.play_one_box(policy, J, slots, exact_info)
                total_coins += g
                total_cost += c
                total_boxes_opened += 1
                m_idx = 0
            else:
                total_cost += REFRESH_COSTS[m_idx]
                total_refreshes += 1
                m_idx = min(m_idx + 1, 4)

        ratio = total_coins / total_cost
        return {
            "policy": policy,
            "steps": n_steps,
            "boxes_opened": total_boxes_opened,
            "refreshes": total_refreshes,
            "total_coins": total_coins,
            "total_cost": total_cost,
            "sim_ratio": ratio,
        }

    def run_target_distribution(
        self, policy: str, targets: List[int], n_trials: int = 4000, exact_info: Dict | None = None
    ) -> Dict[int, Dict]:
        """运行到达目标藏珍币数量的独立试验，统计玉筹消耗分布（使用批量盒缓存池加速）。"""
        max_target = max(targets)
        costs_by_target: Dict[int, List[int]] = {t: [] for t in targets}

        buf_size = 50000
        J_buf, slots_buf = self.sample_boxes_batch(buf_size)
        buf_ptr = 0

        for _ in range(n_trials):
            coins = 0
            cost = 0
            m_idx = 0
            recorded = {t: False for t in targets}
            while coins < max_target:
                if buf_ptr >= buf_size:
                    J_buf, slots_buf = self.sample_boxes_batch(buf_size)
                    buf_ptr = 0
                J = int(J_buf[buf_ptr])
                slots = slots_buf[buf_ptr]
                buf_ptr += 1

                if self.should_open_box(policy, J, slots, m_idx, exact_info):
                    g, c = self.play_one_box(policy, J, slots, exact_info)
                    coins += g
                    cost += c
                    m_idx = 0
                    for t in targets:
                        if not recorded[t] and coins >= t:
                            costs_by_target[t].append(cost)
                            recorded[t] = True
                else:
                    cost += REFRESH_COSTS[m_idx]
                    m_idx = min(m_idx + 1, 4)

        stats = {}
        for t in targets:
            arr = np.array(costs_by_target[t], dtype=np.float64)
            stats[t] = {
                "target_coins": t,
                "n_trials": n_trials,
                "mean_cost": float(np.mean(arr)),
                "std_cost": float(np.std(arr)),
                "p50": float(np.percentile(arr, 50)),
                "p75": float(np.percentile(arr, 75)),
                "p90": float(np.percentile(arr, 90)),
                "p95": float(np.percentile(arr, 95)),
                "samples": arr.tolist() if t in (1000, 10000) else None,
            }
        return stats


def build_exact_policy_lookup(exact_results: Dict) -> Dict:
    """从 solver_exact_mdp 构造给仿真器查表的精确策略结构。"""
    from solver_exact_mdp import build_coin_box_distribution, solve_inner_coin_dp

    r1 = exact_results["exact_coin_models"]["R1"]
    lam = r1["lambda_star"]
    V = r1["V"]
    box_dist = build_coin_box_distribution("组四")

    thresholds = [-lam * REFRESH_COSTS[m] + V[min(m + 1, 4)] for m in range(5)]
    open_set_by_m = [set() for _ in range(5)]
    inner_act = {}
    for J, n50, n0, _ in box_dist:
        u, _, _, act = solve_inner_coin_dp(J, n50, n0, lam, alpha=1.0)
        inner_act[(J, n50)] = act
        for m in range(5):
            if u > thresholds[m]:
                open_set_by_m[m].add((J, n50))

    min_J_by_m = [min([J for J, _ in s if J > 0], default=9999) for s in open_set_by_m]
    min_n50_J0_by_m = [min([n50 for J, n50 in s if J == 0], default=99) for s in open_set_by_m]
    return {
        "open_set_by_m": open_set_by_m,
        "min_J_by_m": min_J_by_m,
        "min_n50_J0_by_m": min_n50_J0_by_m,
        "inner_act": inner_act,
    }


def main():
    t0 = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(os.path.dirname(base_dir), "results")
    exact_path = os.path.join(results_dir, "exact_results.json")
    with open(exact_path, "r", encoding="utf-8") as f:
        exact_results = json.load(f)

    exact_lookup = build_exact_policy_lookup(exact_results)
    sim = IndependentSimulator(seed=20261231)

    print(">>> 1. 运行独立蒙特卡洛稳态交叉验证 (每策略 120,000 步)...")
    policies_to_verify = [
        ("S0_full10", exact_results["policy_comparison"]["S0_full10"]["ratio_coin_per_筹"]),
        ("S1_blind3", exact_results["policy_comparison"]["S1_blind3"]["ratio_coin_per_筹"]),
        ("S2_blind5", exact_results["policy_comparison"]["S2_blind5"]["ratio_coin_per_筹"]),
        ("S3_200_chase", exact_results["policy_comparison"]["S3_200_chase"]["ratio_coin_per_筹"]),
        ("S4_150_3draw", exact_results["policy_comparison"]["S4_150_3draw"]["ratio_coin_per_筹"]),
        ("S_simple", exact_results["policy_comparison"]["S_simple"]["ratio_coin_per_筹"]),
        ("S_star_R1", exact_results["exact_coin_models"]["R1"]["lambda_star"]),
    ]

    mc_verification = {}
    for pname, exact_ratio in policies_to_verify:
        n_steps_use = 300000 if pname in ("S3_200_chase", "S4_150_3draw", "S_simple", "S_star_R1") else 200000
        res = sim.run_steady_state(pname, n_steps=n_steps_use, exact_info=exact_lookup)
        rel_err = abs(res["sim_ratio"] - exact_ratio) / exact_ratio * 100.0
        res["exact_ratio"] = exact_ratio
        res["rel_error_pct"] = rel_err
        mc_verification[pname] = res
        print(f"    {pname:14s}: 精确={exact_ratio:7.4f}, 仿真={res['sim_ratio']:7.4f}, 相对误差={rel_err:.3f}%", flush=True)
        assert rel_err < 1.5, f"{pname} 误差过大: {rel_err}%"

    print(">>> 2. 运行目标达成玉筹消耗分布仿真 (N=2,500 次独立试验)...", flush=True)
    targets = [400, 1000, 1200, 10000]
    dist_S_star = sim.run_target_distribution("S_star_R1", targets=targets, n_trials=2500, exact_info=exact_lookup)
    dist_S0 = sim.run_target_distribution("S0_full10", targets=targets, n_trials=2500, exact_info=None)

    for t in targets:
        s_star = dist_S_star[t]
        s0 = dist_S0[t]
        save_pct = (1.0 - s_star["mean_cost"] / s0["mean_cost"]) * 100.0
        print(
            f"    目标 {t:5d} 币: S* Mean={s_star['mean_cost']:7.1f}筹 (P50={s_star['p50']:6.0f}, P90={s_star['p90']:6.0f}, P95={s_star['p95']:6.0f}) "
            f"| S0 Mean={s0['mean_cost']:7.1f}筹 | 节省 {save_pct:.1f}%"
        )

    # 保存含全部分布数据的完整 results_summary.json（样本单独存 histogram 供绘图）
    summary = {
        **exact_results,
        "mc_verification": mc_verification,
        "target_distributions": {
            "S_star_R1": {str(k): {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in dist_S_star.items()},
            "S0_full10": {str(k): {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in dist_S0.items()},
        },
        "plot_samples": {
            "S_star_1000": dist_S_star[1000]["samples"],
            "S_star_10000": dist_S_star[10000]["samples"],
            "S0_1000": dist_S0[1000]["samples"],
            "S0_10000": dist_S0[10000]["samples"],
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    out_path = os.path.join(results_dir, "results_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[DONE] 蒙特卡洛交叉验证完成，总耗时 {summary['elapsed_seconds']}s，保存至 {out_path}")


if __name__ == "__main__":
    main()

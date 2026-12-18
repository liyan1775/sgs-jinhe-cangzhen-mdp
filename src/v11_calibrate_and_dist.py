# -*- coding: utf-8 -*-
"""
《三国杀OL》2026冬至「锦盒藏珍」v1.1 实机校准精确求解与全分布仿真脚本
实机实锤更新：
1. 满 3 抽弃盒后确实重置刷费阶梯为 1 筹，且换新盒需扣 1 玉筹刷新费（精准对应 R1b 口径）。
2. 特殊格替换 1 个组四格（形成 1 特殊 + 6 组四 + 3 组五）。
3. 新增「全币沉底模型」（对包含 50 币在内的所有藏珍币格统一施加权重衰减 alpha_all）。
4. 计算完整欧非概率分布（P10 / P25 / P50 / P75 / P90 / P95），同时对比：
   - 官网均匀基准 (R1b, alpha_all = 1.00)
   - 实盘校准·全币沉底 (R1b, alpha_all = 0.30，拟合 3 份实盘 8,564 筹加权均值 1.862 与 UP 主 1.712)
   - 极端沉底黑盒 (R1b, alpha_all = 0.05)
"""

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np

from data_config import (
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
    validate_config,
)
from solver_exact_mdp import build_coin_box_distribution, compute_bang_bang_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
BUILD_DIR = os.path.join(ROOT, "video", "build")


def solve_r1b_allcoin_mdp(box_dist: List[Tuple[int, int, int, float]], alpha_all: float) -> Dict:
    """
    精确求解 R1b 口径下（开盒/弃盒结束换下一盒付 1 筹并重置阶梯）的全币衰减 MDP。
    所有藏珍币格（包括组四的 50 币）抽中权重 = alpha_all；0 币格权重 = 1.0。
    """
    def inner_dp(J: int, n50: int, n0: int, lam: float):
        hj = 1 if J > 0 else 0
        dp = {}
        act = {}
        for k in range(TOTAL_BOX_SLOTS, -1, -1):
            rem = TOTAL_BOX_SLOTS - k
            for j in range(min(hj, rem) + 1):
                for a in range(min(n50, rem - j) + 1):
                    z = rem - j - a
                    if z > n0:
                        continue
                    if k == TOTAL_BOX_SLOTS:
                        dp[(j, a, z)] = (0.0, 0.0, 0.0)
                        act[(j, a, z)] = "END"
                        continue
                    cn = float(DRAW_COSTS[k])
                    tw = alpha_all * (j + a) + 1.0 * z
                    eu, er, ec = -lam * cn, 0.0, cn
                    if j > 0:
                        p = (alpha_all * j) / tw
                        u, r, c = dp[(0, a, z)]
                        eu += p * (J + u); er += p * (J + r); ec += p * c
                    if a > 0:
                        p = (alpha_all * a) / tw
                        u, r, c = dp[(j, a - 1, z)]
                        eu += p * (50.0 + u); er += p * (50.0 + r); ec += p * c
                    if z > 0:
                        p = (1.0 * z) / tw
                        u, r, c = dp[(j, a, z - 1)]
                        eu += p * u; er += p * r; ec += p * c
                    if k >= MIN_DRAWS_TO_ABANDON and eu <= 0.0:
                        dp[(j, a, z)] = (0.0, 0.0, 0.0)
                        act[(j, a, z)] = "STOP"
                    else:
                        dp[(j, a, z)] = (eu, er, ec)
                        act[(j, a, z)] = "DRAW"
        u0, r0, c0 = dp[(hj, n50, n0)]
        # R1b: 弃盒或开完换新盒需付 1 玉筹刷新费
        return (u0 - lam * 1.0, r0, c0 + 1.0), act

    def eval_g(lam: float):
        res = [(J, n50, n0, p, *inner_dp(J, n50, n0, lam)) for J, n50, n0, p in box_dist]
        V = np.zeros(5, dtype=np.float64)
        g = 0.0
        for _ in range(45):
            ths = [-lam * REFRESH_COSTS[m] + V[min(m + 1, 4)] for m in range(5)]
            A = np.zeros((5, 5), dtype=np.float64)
            b = np.zeros(5, dtype=np.float64)
            for m in range(5):
                p_op = sum(p for _, _, _, p, (u, _, _), _ in res if u > ths[m])
                ev_op = sum(p * u for _, _, _, p, (u, _, _), _ in res if u > ths[m])
                p_ref = 1.0 - p_op
                A[m, 0] = 1.0
                if m > 0:
                    A[m, m] += 1.0
                nm = min(m + 1, 4)
                if nm > 0:
                    A[m, nm] -= p_ref
                b[m] = ev_op - p_ref * lam * REFRESH_COSTS[m]
            sol = np.linalg.solve(A, b)
            Vn = np.array([0.0, sol[1], sol[2], sol[3], sol[4]], dtype=np.float64)
            if abs(sol[0] - g) < 1e-11 and np.max(np.abs(Vn - V)) < 1e-11:
                V, g = Vn, float(sol[0])
                break
            V, g = Vn, float(sol[0])
        return g, V, res

    lo, hi = 0.0, 10.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if eval_g(mid)[0] > 0:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    g_res, V, res = eval_g(lam)
    ths = [-lam * REFRESH_COSTS[m] + V[min(m + 1, 4)] for m in range(5)]

    open_set_by_m = []
    thresholds_summary = {}
    for m in range(5):
        ops = set((J, n50) for J, n50, _, _, (u, _, _), _ in res if u > ths[m])
        open_set_by_m.append(ops)
        p_op = sum(p for J, n50, _, p, (u, _, _), _ in res if u > ths[m])
        min_j = min([J for J, _ in ops if J > 0], default=None)
        min_n50 = min([n50 for J, n50 in ops if J == 0], default=None)
        thresholds_summary[f"m={m}(刷费{REFRESH_COSTS[m]})"] = {
            "open_prob": round(p_op, 6),
            "min_J_opened": min_j,
            "min_n50_when_J0": min_n50,
        }

    inner_act = {(J, n50): act for J, n50, _, _, _, act in res}
    chase3 = {}
    for J, n50, n0, _, _, act in res:
        if n50 == 0 and J in (100, 200, 300, 400):
            chase3[f"J={J}"] = act.get((1, 0, n0 - 3), "N/A")

    return {
        "alpha_all": alpha_all,
        "reset_mode": "R1b",
        "lambda_star": lam,
        "g_residual": g_res,
        "V": V.tolist(),
        "cost_1000_expected": 1000.0 / lam,
        "cost_10000_expected": 10000.0 / lam,
        "thresholds_summary": thresholds_summary,
        "chase_after_3_miss_n50_0": chase3,
        "_lookup": {"open_set_by_m": open_set_by_m, "inner_act": inner_act},
    }


def eval_r1b_policy_exact(box_dist: List[Tuple[int, int, int, float]], policy_name: str, alpha_all: float = 1.0) -> Dict:
    """在统一 R1b 口径（开完/弃盒下一盒付1筹并重置阶梯）下计算基准策略效率。"""
    def dp_fixed(J, n50, n0, mode):
        hj = 1 if J > 0 else 0
        memo = {}
        def dfs(j, a, z):
            if (j, a, z) in memo:
                return memo[(j, a, z)]
            k = TOTAL_BOX_SLOTS - (j + a + z)
            if k == TOTAL_BOX_SLOTS:
                return 0.0, 0.0
            if mode == "full10":
                pass
            elif mode == "fix3" and k >= 3:
                return 0.0, 0.0
            elif mode == "fix5" and k >= 5:
                return 0.0, 0.0
            elif mode == "s3_chase" and k >= 3:
                if (J > 0 and j == 0) or (J == 0 and a == 0):
                    return 0.0, 0.0
            elif mode == "s_simple_r1b" and k >= 3:
                if not (J >= 200 and j == 1):
                    return 0.0, 0.0
            cn = float(DRAW_COSTS[k])
            tw = alpha_all * (j + a) + 1.0 * z
            er, ec = 0.0, cn
            if j > 0:
                p = alpha_all * j / tw; r1, c1 = dfs(0, a, z); er += p*(J+r1); ec += p*c1
            if a > 0:
                p = alpha_all * a / tw; r1, c1 = dfs(j, a-1, z); er += p*(50+r1); ec += p*c1
            if z > 0:
                p = z / tw; r1, c1 = dfs(j, a, z-1); er += p*r1; ec += p*c1
            memo[(j, a, z)] = (er, ec)
            return er, ec
        return dfs(hj, n50, n0)

    P = np.zeros((5, 5))
    r_m = np.zeros(5)
    c_m = np.zeros(5)
    for m in range(5):
        p_op = 0.0
        for J, n50, n0, p in box_dist:
            tot = J + 50 * n50
            if policy_name == "S0_full10":
                op, (er, ec) = True, dp_fixed(J, n50, n0, "full10")
            elif policy_name == "S1_blind3":
                op, (er, ec) = True, dp_fixed(J, n50, n0, "fix3")
            elif policy_name == "S2_blind5":
                op, (er, ec) = True, dp_fixed(J, n50, n0, "fix5")
            elif policy_name == "S3_200_chase":
                op = tot >= 200
                er, ec = dp_fixed(J, n50, n0, "s3_chase") if op else (0.0, 0.0)
            elif policy_name == "S_simple_R1b":
                # R1b 实锤简明法则：刷费1~3筹开>=100币；涨到4~5筹有50币即开洗回1筹
                th = 100 if m <= 2 else 50
                op = tot >= th
                er, ec = dp_fixed(J, n50, n0, "s_simple_r1b") if op else (0.0, 0.0)
            else:
                raise ValueError(policy_name)
            if op:
                p_op += p
                r_m[m] += p * er
                c_m[m] += p * (ec + 1.0)  # R1b 弃盒/开完付 1 筹换新盒
        p_ref = 1.0 - p_op
        c_m[m] += p_ref * REFRESH_COSTS[m]
        P[m, 0] += p_op
        P[m, min(m + 1, 4)] += p_ref

    pi = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(500):
        pi = pi @ P
    pi /= np.sum(pi)
    avg_r = float(np.dot(pi, r_m))
    avg_c = float(np.dot(pi, c_m))
    return {
        "policy": policy_name,
        "ratio_coin_per_筹": avg_r / avg_c,
        "cost_per_1000_coins": 1000.0 / (avg_r / avg_c),
        "cost_per_10000_coins": 10000.0 / (avg_r / avg_c),
    }


class R1bSimulator:
    """支持全币权重衰减 alpha_all 的独立 R1b 蒙特卡洛仿真器。"""
    def __init__(self, seed: int = 20261219):
        self.rng = np.random.default_rng(seed)
        self.pool_probs = np.array([POOL_TRIGGER_PROBS[k] for k in ["组一库", "组二库", "组三库", "基础盒"]])
        def prep(items):
            p = np.array([float(it[2]) for it in items]); p /= p.sum()
            c = np.array([it[1] if it[0] == "藏珍币" else 0 for it in items], dtype=np.int32)
            return p, c
        self.g1_p, self.g1_c = prep(GROUP1_ITEMS)
        self.g2_p, self.g2_c = prep(GROUP2_ITEMS)
        self.g3_p, self.g3_c = prep(GROUP3_ITEMS)
        self.g4_p, self.g4_c = prep(GROUP4_ITEMS)
        self.g5_p, self.g5_c = prep(GROUP5_ITEMS)

    def sample_batch(self, n: int):
        pools = self.rng.choice(4, size=n, p=self.pool_probs)
        slots = np.zeros((n, 10), dtype=np.int32)
        J = np.zeros(n, dtype=np.int32)
        slots[:, :7] = self.g4_c[self.rng.choice(len(self.g4_p), size=(n, 7), p=self.g4_p)]
        slots[:, 7:] = self.g5_c[self.rng.choice(len(self.g5_p), size=(n, 3), p=self.g5_p)]
        for idx, (gp, gc) in [(0, (self.g1_p, self.g1_c)), (1, (self.g2_p, self.g2_c)), (2, (self.g3_p, self.g3_c))]:
            mask = pools == idx
            cnt = int(np.sum(mask))
            if cnt > 0:
                sp = gc[self.rng.choice(len(gp), size=cnt, p=gp)]
                slots[mask, 0] = sp
                J[mask] = sp
        return J, slots

    def draw_order_weighted(self, slots: np.ndarray, alpha_all: float) -> np.ndarray:
        if alpha_all >= 0.999:
            return self.rng.permutation(10)
        w = np.where(slots > 0, alpha_all, 1.0)
        # Efraimidis-Spirakis 无放回加权精确采样: key = u^(1/w) 降序排列
        u = self.rng.uniform(1e-12, 1.0, size=10)
        keys = np.log(u) / w
        return np.argsort(-keys)

    def play_exact_lookup(self, J: int, slots: np.ndarray, lookup: Dict, alpha_all: float) -> Tuple[int, int]:
        n50_init = int(np.sum(slots[1:] == 50)) if J > 0 else int(np.sum(slots == 50))
        act_map = lookup["inner_act"][(J, n50_init)]
        order = self.draw_order_weighted(slots, alpha_all)
        rem_mask = np.ones(10, dtype=bool)
        gained, cost = 0, 0
        for k in range(10):
            idx = int(order[k])
            rem_mask[idx] = False
            gained += int(slots[idx])
            cost += DRAW_COSTS[k]
            drawn = k + 1
            if drawn == 10:
                break
            if drawn >= 3:
                j_rem = 1 if (J > 0 and rem_mask[0]) else 0
                a_rem = int(np.sum(slots[1:][rem_mask[1:]] == 50)) if J > 0 else int(np.sum(slots[rem_mask] == 50))
                z_rem = (10 - drawn) - j_rem - a_rem
                if act_map.get((j_rem, a_rem, z_rem), "STOP") != "DRAW":
                    break
        return gained, cost + 1  # R1b 付 1 筹重置

    def run_steady(self, lookup: Dict, alpha_all: float, n_steps: int = 160000) -> float:
        J_all, s_all = self.sample_batch(n_steps)
        tot_coins, tot_cost, m = 0, 0, 0
        for i in range(n_steps):
            J = int(J_all[i]); slots = s_all[i]
            n50 = int(np.sum(slots[1:] == 50)) if J > 0 else int(np.sum(slots == 50))
            if (J, n50) in lookup["open_set_by_m"][m]:
                g, c = self.play_exact_lookup(J, slots, lookup, alpha_all)
                tot_coins += g; tot_cost += c; m = 0
            else:
                tot_cost += REFRESH_COSTS[m]; m = min(m + 1, 4)
        return tot_coins / tot_cost

    def run_target_dist(self, lookup: Dict | None, alpha_all: float, targets: List[int], n_trials: int = 2500):
        max_t = max(targets)
        res = {t: [] for t in targets}
        buf_n = 60000
        J_buf, s_buf = self.sample_batch(buf_n)
        ptr = 0
        for _ in range(n_trials):
            coins, cost, m = 0, 0, 0
            rec = {t: False for t in targets}
            while coins < max_t:
                if ptr >= buf_n:
                    J_buf, s_buf = self.sample_batch(buf_n); ptr = 0
                J = int(J_buf[ptr]); slots = s_buf[ptr]; ptr += 1
                if lookup is None:
                    # S0_full10 对照
                    coins += int(np.sum(slots)); cost += 118
                else:
                    n50 = int(np.sum(slots[1:] == 50)) if J > 0 else int(np.sum(slots == 50))
                    if (J, n50) in lookup["open_set_by_m"][m]:
                        g, c = self.play_exact_lookup(J, slots, lookup, alpha_all)
                        coins += g; cost += c; m = 0
                    else:
                        cost += REFRESH_COSTS[m]; m = min(m + 1, 4)
                        continue
                for t in targets:
                    if not rec[t] and coins >= t:
                        res[t].append(cost); rec[t] = True
        stats, samples = {}, {}
        for t in targets:
            arr = np.array(res[t], dtype=np.float64)
            stats[str(t)] = {
                "target_coins": t,
                "n_trials": n_trials,
                "mean_cost": round(float(np.mean(arr)), 1),
                "std_cost": round(float(np.std(arr)), 1),
                "p10": round(float(np.percentile(arr, 10)), 0),
                "p25": round(float(np.percentile(arr, 25)), 0),
                "p50": round(float(np.percentile(arr, 50)), 0),
                "p75": round(float(np.percentile(arr, 75)), 0),
                "p90": round(float(np.percentile(arr, 90)), 0),
                "p95": round(float(np.percentile(arr, 95)), 0),
            }
            if t in (1000, 10000):
                samples[str(t)] = arr.tolist()
        return stats, samples


def main():
    t0 = time.time()
    validate_config()
    box_dist = build_coin_box_distribution("组四")

    print(">>> 1. 求解 R1b 全谱段全币沉底 MDP (alpha_all = 1.00 ~ 0.05)...")
    alphas = [1.0, 0.5, 0.35, 0.30, 0.25, 0.20, 0.10, 0.05]
    allcoin_curve = []
    lookups = {}
    for a in alphas:
        r = solve_r1b_allcoin_mdp(box_dist, a)
        lk = r.pop("_lookup")
        if a in (1.0, 0.30, 0.05):
            lookups[a] = lk
        allcoin_curve.append(r)
        print(f"    alpha_all={a:4.2f}: lam*={r['lambda_star']:.4f} 币/筹 | 1000币={r['cost_1000_expected']:5.1f}筹 | m0~m4={[(k, v['min_n50_when_J0']) for k,v in r['thresholds_summary'].items()]}")

    print(">>> 2. 求解 R1b 统一口径下基准策略对比...")
    policies = {}
    for p in ["S0_full10", "S1_blind3", "S2_blind5", "S3_200_chase", "S_simple_R1b"]:
        res = eval_r1b_policy_exact(box_dist, p, alpha_all=1.0)
        policies[p] = res
        print(f"    {p:14s}: {res['ratio_coin_per_筹']:.4f} 币/筹 | 1000币={res['cost_per_1000_coins']:.1f}筹")

    print(">>> 3. 独立蒙特卡洛交叉验证 (R1b alpha=1.0 & alpha=0.30)...")
    sim = R1bSimulator(seed=20261219)
    mc_ver = {}
    for a in [1.0, 0.30]:
        ex_lam = next(x["lambda_star"] for x in allcoin_curve if x["alpha_all"] == a)
        sim_lam = sim.run_steady(lookups[a], alpha_all=a, n_steps=180000)
        err = abs(sim_lam - ex_lam) / ex_lam * 100.0
        mc_ver[f"R1b_alpha_{a:.2f}"] = {"exact": ex_lam, "sim": sim_lam, "rel_err_pct": round(err, 3)}
        print(f"    R1b α_all={a:.2f}: exact={ex_lam:.4f}, sim={sim_lam:.4f}, err={err:.3f}%")
        assert err < 1.5

    print(">>> 4. 完整欧非概率分布仿真 (N=2,500 次试验: 均匀 α=1.0 vs 实盘校准 α=0.30 vs 全清 S0)...")
    targets = [400, 1000, 1200, 10000]
    dist_unif, smp_unif = sim.run_target_dist(lookups[1.0], 1.0, targets, n_trials=2500)
    dist_cal, smp_cal = sim.run_target_dist(lookups[0.30], 0.30, targets, n_trials=2500)
    dist_s0, _ = sim.run_target_dist(None, 1.0, targets, n_trials=2000)

    for label, d in [("官网均匀 R1b α=1.00", dist_unif), ("实盘校准 R1b α=0.30", dist_cal)]:
        print(f"    [{label}]")
        for t in ["400", "1000", "1200", "10000"]:
            x = d[t]
            print(f"      目标{t:>5s}币: 均值={x['mean_cost']:6.1f} | P10={x['p10']:5.0f} | P25={x['p25']:5.0f} | P50={x['p50']:5.0f} | P75={x['p75']:5.0f} | P90={x['p90']:5.0f} | P95={x['p95']:5.0f}")

    # 合并旧 results_summary.json 中的元宝 ROI / bang_bang / free_13d 字段
    old_path = os.path.join(RESULTS_DIR, "results_summary.json")
    with open(old_path, "r", encoding="utf-8") as f:
        old_data = json.load(f)

    # 新增 R1b 校尉回血参考 (+4.43% 同比例折算)
    v11_summary = {
        "version": "1.1-R1b-calibrated",
        "calibration_note": "基于 UP 主 4 张实机截图实锤：满 3 抽弃盒重置刷费为 1 筹，换新盒付 1 筹 (R1b)；结合 3 份实盘样本 (8,564 筹 -> 15,950 币，均值 1.862 币/筹，UP 主 584 筹 -> 1,000 币 = 1.712 币/筹)，拟合全币沉底校准档 α_all = 0.30 (1.722 币/筹)。",
        "empirical_samples": [
            {"name": "@敌法玛吉纳", "cost": 4000, "coins": 6500, "ratio": 1.625},
            {"name": "UP主(暗影冲到死)", "cost": 584, "coins": 1000, "ratio": 1.7123},
            {"name": "@平明客", "cost": 3980, "coins": 8450, "ratio": 2.1231},
        ],
        "bang_bang": compute_bang_bang_metrics(),
        "r1b_allcoin_curve": allcoin_curve,
        "r1b_policy_comparison": policies,
        "r1b_mc_verification": mc_ver,
        "target_distributions_v11": {
            "R1b_uniform_a100": dist_unif,
            "R1b_calibrated_a030": dist_cal,
            "S0_full10_R1b": dist_s0,
        },
        "jiangyin_recycle_ratio_boost_pct": round((old_data["exact_coin_models"]["R1_jiangyin_recycle"]["lambda_star"] / old_data["exact_coin_models"]["R1"]["lambda_star"] - 1) * 100, 2),
        "free_only_13d": old_data["policy_comparison"]["S_free_only_13d"],
        "yuanbao_models": old_data["yuanbao_models"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(BUILD_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(v11_summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(BUILD_DIR, "mc_samples_v11.json"), "w", encoding="utf-8") as f:
        json.dump({"uniform": smp_unif, "calibrated": smp_cal}, f)
    print(f"[DONE] v1.1 求解与分布仿真完成！耗时 {v11_summary['elapsed_seconds']}s")


if __name__ == "__main__":
    main()

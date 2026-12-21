"""一键评测脚本：运行全部 28 例 Benchmark、梯度 A（多规模 Fast-Path 消融）与梯度 B（归约维 K 深度扩展性）。"""

from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
import tempfile
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate_benchmarks import (
    mlir_gemm_direct,
    mlir_gemm_interchange,
    mlir_gemm_interchange_rect,
    mlir_gemm_rect,
    mlir_matadd,
    tir_gemm,
    tir_gemm_rect,
    tir_matadd,
)
from symcheck.solver.z3_checker import check_equivalence

RESULTS = ROOT / "results"


def run_benchmark_suite() -> tuple[list[dict], int, int]:
    manifest = json.loads((ROOT / "benchmarks" / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    matched = 0

    print("=" * 104)
    print(f"{'ID':<28} {'组别':<16} {'预期':<14} {'实际':<14} {'FP/Z3':<9} {'DAG':>5} {'耗时(ms)':>9} {'判定'}")
    print("-" * 104)
    for item in manifest:
        rep = check_equivalence(ROOT / item["source"], ROOT / item["target"], use_fast_path=True)
        ok = rep.status == item["expected"]
        if ok:
            matched += 1
        fp_z3 = f"{rep.fast_path_hits}/{rep.z3_calls}"
        print(
            f"{item['id']:<28} {item['group']:<16} {item['expected']:<14} {rep.status:<14} "
            f"{fp_z3:<9} {rep.dag_nodes_c00:>5} {rep.total_ms:>9.2f} {'OK' if ok else 'MISMATCH'}"
        )
        rows.append({
            "id": item["id"],
            "group": item["group"],
            "description": item["description"],
            "expected": item["expected"],
            "actual": rep.status,
            "match": ok,
            "total_cells": rep.total_cells,
            "dag_nodes_c00": rep.dag_nodes_c00,
            "fast_path_hits": rep.fast_path_hits,
            "z3_calls": rep.z3_calls,
            "parse_ms": round(rep.parse_ms, 3),
            "exec_ms": round(rep.exec_ms, 3),
            "solve_ms": round(rep.solve_ms, 3),
            "total_ms": round(rep.total_ms, 3),
            "location": rep.location or "",
            "detail": rep.detail,
        })
    print("=" * 104)
    print(f"Benchmark 总结：{matched}/{len(manifest)} 全部符合预期 ({matched / len(manifest) * 100:.1f}%)\n")

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "benchmark_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "benchmark_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, matched, len(manifest)


def run_scaling_ablation(repeats: int = 3) -> list[dict]:
    sizes = [2, 4, 8, 16, 32]
    workloads = [
        ("MatAdd_Direct", lambda n: (tir_matadd(n), mlir_matadd(n))),
        ("GEMM_Direct", lambda n: (tir_gemm(n), mlir_gemm_direct(n))),
        ("GEMM_Interchange", lambda n: (tir_gemm(n), mlir_gemm_interchange(n))),
        ("GEMM_TransposeBug", lambda n: (tir_gemm(n), mlir_gemm_direct(n, transpose_b=True))),
    ]

    rows = []
    print("=" * 98)
    print("梯度 A：方阵规模放大（2x2 -> 32x32）与结构快速路径消融")
    print(f"{'工作负载':<20} {'尺寸':<7} {'FastPath开(ms)':>14} {'FastPath关(ms)':>14} {'加速比':>9} {'FP/Z3(开)':>11} {'状态':>13}")
    print("-" * 98)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, gen in workloads:
            for n in sizes:
                src_text, tgt_text = gen(n)
                s_path = tmp_dir / f"{name}_{n}.tir"
                t_path = tmp_dir / f"{name}_{n}.mlir"
                s_path.write_text(src_text, encoding="utf-8")
                t_path.write_text(tgt_text, encoding="utf-8")

                rep_cnt = 1 if (n == 32 and name in ("GEMM_Interchange", "GEMM_TransposeBug")) else repeats
                on_times, off_times = [], []
                last_on = None
                for _ in range(rep_cnt):
                    r_on = check_equivalence(s_path, t_path, use_fast_path=True)
                    r_off = check_equivalence(s_path, t_path, use_fast_path=False)
                    on_times.append(r_on.total_ms)
                    off_times.append(r_off.total_ms)
                    last_on = r_on

                avg_on = sum(on_times) / len(on_times)
                avg_off = sum(off_times) / len(off_times)
                speedup = avg_off / avg_on if avg_on > 0 else 1.0
                fp_z3 = f"{last_on.fast_path_hits}/{last_on.z3_calls}"
                print(
                    f"{name:<20} {f'{n}x{n}':<7} {avg_on:>14.2f} {avg_off:>14.2f} "
                    f"{speedup:>8.2f}x {fp_z3:>11} {last_on.status:>13}"
                )
                rows.append({
                    "workload": name,
                    "size": n,
                    "cells": n * n,
                    "fastpath_on_ms": round(avg_on, 3),
                    "fastpath_off_ms": round(avg_off, 3),
                    "speedup": round(speedup, 2),
                    "fast_path_hits": last_on.fast_path_hits,
                    "z3_calls": last_on.z3_calls,
                    "status": last_on.status,
                })
    print("=" * 98 + "\n")

    with (RESULTS / "scaling_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_k_depth_scaling() -> list[dict]:
    """梯度 B：固定 4x4 输出格，拉长归约维 K（4 -> 512），测量 DAG 深度、执行/求解耗时与峰值内存。"""
    ks = [4, 16, 64, 256, 512]
    rows = []
    print("=" * 102)
    print("梯度 B：固定 4x4 输出、归约维 K 拉长压测（GEMM Direct vs Interchange）")
    print(f"{'K 维度':<8} {'单格 DAG 节点':>13} {'Direct-FP(ms)':>14} {'Interchange-Z3(ms)':>19} {'Z3 求解占比':>12} {'峰值内存(MB)':>13}")
    print("-" * 102)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for k in ks:
            s_path = tmp_dir / f"gemm_4x4x{k}.tir"
            t_dir_path = tmp_dir / f"gemm_dir_4x4x{k}.mlir"
            t_ikj_path = tmp_dir / f"gemm_ikj_4x4x{k}.mlir"
            s_path.write_text(tir_gemm_rect(4, 4, k), encoding="utf-8")
            t_dir_path.write_text(mlir_gemm_rect(4, 4, k), encoding="utf-8")
            t_ikj_path.write_text(mlir_gemm_interchange_rect(4, 4, k), encoding="utf-8")

            r_dir = check_equivalence(s_path, t_dir_path, use_fast_path=True)
            tracemalloc.start()
            r_ikj = check_equivalence(s_path, t_ikj_path, use_fast_path=True)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = peak_bytes / (1024 * 1024)
            z3_pct = (r_ikj.solve_ms / r_ikj.total_ms * 100.0) if r_ikj.total_ms > 0 else 0.0

            print(
                f"{k:<8} {r_ikj.dag_nodes_c00:>13} {r_dir.total_ms:>14.2f} {r_ikj.total_ms:>19.2f} "
                f"{z3_pct:>11.1f}% {peak_mb:>13.2f}"
            )
            rows.append({
                "k": k,
                "dag_nodes_c00": r_ikj.dag_nodes_c00,
                "direct_fp_ms": round(r_dir.total_ms, 3),
                "interchange_total_ms": round(r_ikj.total_ms, 3),
                "interchange_exec_ms": round(r_ikj.exec_ms, 3),
                "interchange_solve_ms": round(r_ikj.solve_ms, 3),
                "z3_ratio_pct": round(z3_pct, 1),
                "peak_mb": round(peak_mb, 2),
                "status": r_ikj.status,
            })
    print("=" * 102)

    with (RESULTS / "k_depth_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> int:
    _, matched, total = run_benchmark_suite()
    run_scaling_ablation(repeats=3)
    run_k_depth_scaling()
    print(f"\n结果已保存至 {RESULTS}/benchmark_results.csv、scaling_ablation.csv 与 k_depth_scaling.csv")
    return 0 if matched == total else 1


if __name__ == "__main__":
    raise SystemExit(main())

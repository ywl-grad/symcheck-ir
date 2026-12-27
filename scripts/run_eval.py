"""一键评测脚本：运行全部 36 例 Benchmark、梯度 A（三级 Fast-Path 消融）与梯度 B（归约维 K 深度扩展性）。"""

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

    print("=" * 116)
    print(f"{'ID':<30} {'组别':<16} {'预期':<14} {'实际':<14} {'S/C/Z3':<11} {'DAG':>5} {'耗时(ms)':>9} {'判定'}")
    print("-" * 116)
    for item in manifest:
        rep = check_equivalence(ROOT / item["source"], ROOT / item["target"], fast_path_mode="canonical")
        ok = rep.status == item["expected"]
        if ok:
            matched += 1
        scz = f"{rep.structural_hits}/{rep.canonical_hits}/{rep.z3_calls}"
        print(
            f"{item['id']:<30} {item['group']:<16} {item['expected']:<14} {rep.status:<14} "
            f"{scz:<11} {rep.dag_nodes_c00:>5} {rep.total_ms:>9.2f} {'OK' if ok else 'MISMATCH'}"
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
            "structural_hits": rep.structural_hits,
            "canonical_hits": rep.canonical_hits,
            "z3_calls": rep.z3_calls,
            "parse_ms": round(rep.parse_ms, 3),
            "exec_ms": round(rep.exec_ms, 3),
            "solve_ms": round(rep.solve_ms, 3),
            "total_ms": round(rep.total_ms, 3),
            "location": rep.location or "",
            "detail": rep.detail,
        })
    print("=" * 116)
    print(f"Benchmark 总结：{matched}/{len(manifest)} 全部符合预期 ({matched / len(manifest) * 100:.1f}%)\n")

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "benchmark_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "benchmark_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, matched, len(manifest)


def run_scaling_ablation(repeats: int = 3) -> list[dict]:
    """梯度 A：方阵规模放大（2x2 -> 32x32）与三级消融（Off vs Structural vs Canonical）。"""
    sizes = [2, 4, 8, 16, 32]
    workloads = [
        ("MatAdd_Direct", lambda n: (tir_matadd(n), mlir_matadd(n))),
        ("GEMM_Direct", lambda n: (tir_gemm(n), mlir_gemm_direct(n))),
        ("GEMM_Interchange", lambda n: (tir_gemm(n), mlir_gemm_interchange(n))),
        ("GEMM_TransposeBug", lambda n: (tir_gemm(n), mlir_gemm_direct(n, transpose_b=True))),
    ]

    rows = []
    print("=" * 118)
    print("梯度 A：方阵规模放大（2x2 -> 32x32）与三级 Fast-Path 消融（Off / Structural / Canonical）")
    print(
        f"{'工作负载':<20} {'尺寸':<6} {'Off(ms)':>10} {'Struct(ms)':>11} {'Canon(ms)':>11} "
        f"{'S加速':>8} {'C加速':>8} {'C模式S/C/Z3':>14} {'状态':>14}"
    )
    print("-" * 118)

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
                off_times, struct_times, canon_times = [], [], []
                last_struct = None
                last_canon = None
                for _ in range(rep_cnt):
                    r_off = check_equivalence(s_path, t_path, fast_path_mode="off")
                    r_struct = check_equivalence(s_path, t_path, fast_path_mode="structural")
                    r_canon = check_equivalence(s_path, t_path, fast_path_mode="canonical")
                    off_times.append(r_off.total_ms)
                    struct_times.append(r_struct.total_ms)
                    canon_times.append(r_canon.total_ms)
                    last_struct = r_struct
                    last_canon = r_canon

                avg_off = sum(off_times) / len(off_times)
                avg_struct = sum(struct_times) / len(struct_times)
                avg_canon = sum(canon_times) / len(canon_times)
                sp_struct = avg_off / avg_struct if avg_struct > 0 else 1.0
                sp_canon = avg_off / avg_canon if avg_canon > 0 else 1.0
                scz = f"{last_canon.structural_hits}/{last_canon.canonical_hits}/{last_canon.z3_calls}"
                print(
                    f"{name:<20} {f'{n}x{n}':<6} {avg_off:>10.2f} {avg_struct:>11.2f} {avg_canon:>11.2f} "
                    f"{sp_struct:>7.2f}x {sp_canon:>7.2f}x {scz:>14} {last_canon.status:>14}"
                )
                rows.append({
                    "workload": name,
                    "size": n,
                    "cells": n * n,
                    "fastpath_off_ms": round(avg_off, 3),
                    "fastpath_struct_ms": round(avg_struct, 3),
                    "fastpath_canon_ms": round(avg_canon, 3),
                    "speedup_struct": round(sp_struct, 2),
                    "speedup_canon": round(sp_canon, 2),
                    "struct_mode_hits": last_struct.structural_hits,
                    "canon_mode_struct_hits": last_canon.structural_hits,
                    "canon_mode_canon_hits": last_canon.canonical_hits,
                    "canon_mode_z3_calls": last_canon.z3_calls,
                    "status": last_canon.status,
                })
    print("=" * 118 + "\n")

    with (RESULTS / "scaling_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_k_depth_scaling() -> list[dict]:
    """梯度 B：固定 4x4 输出格，拉长归约维 K（4 -> 512），对比 Direct-StructFP、Interchange-StructFP(Z3) 与 Interchange-CanonFP。"""
    ks = [4, 16, 64, 256, 512]
    rows = []
    print("=" * 118)
    print("梯度 B：固定 4x4 输出、归约维 K 拉长压测（Direct-StructFP vs Interchange-Z3 vs Interchange-CanonFP）")
    print(
        f"{'K 维度':<8} {'单格DAG':>9} {'Direct-S(ms)':>13} {'IKJ-Z3(ms)':>12} "
        f"{'IKJ-Canon(ms)':>14} {'Canon加速':>10} {'Z3占比(S)':>10} {'峰值内存(MB)':>13}"
    )
    print("-" * 118)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for k in ks:
            s_path = tmp_dir / f"gemm_4x4x{k}.tir"
            t_dir_path = tmp_dir / f"gemm_dir_4x4x{k}.mlir"
            t_ikj_path = tmp_dir / f"gemm_ikj_4x4x{k}.mlir"
            s_path.write_text(tir_gemm_rect(4, 4, k), encoding="utf-8")
            t_dir_path.write_text(mlir_gemm_rect(4, 4, k), encoding="utf-8")
            t_ikj_path.write_text(mlir_gemm_interchange_rect(4, 4, k), encoding="utf-8")

            r_dir = check_equivalence(s_path, t_dir_path, fast_path_mode="structural")
            tracemalloc.start()
            r_ikj_z3 = check_equivalence(s_path, t_ikj_path, fast_path_mode="structural")
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            r_ikj_canon = check_equivalence(s_path, t_ikj_path, fast_path_mode="canonical")

            peak_mb = peak_bytes / (1024 * 1024)
            z3_pct = (r_ikj_z3.solve_ms / r_ikj_z3.total_ms * 100.0) if r_ikj_z3.total_ms > 0 else 0.0
            canon_sp = r_ikj_z3.total_ms / r_ikj_canon.total_ms if r_ikj_canon.total_ms > 0 else 1.0

            print(
                f"{k:<8} {r_ikj_z3.dag_nodes_c00:>9} {r_dir.total_ms:>13.2f} {r_ikj_z3.total_ms:>12.2f} "
                f"{r_ikj_canon.total_ms:>14.2f} {canon_sp:>9.2f}x {z3_pct:>9.1f}% {peak_mb:>13.2f}"
            )
            rows.append({
                "k": k,
                "dag_nodes_c00": r_ikj_z3.dag_nodes_c00,
                "direct_fp_ms": round(r_dir.total_ms, 3),
                "interchange_z3_ms": round(r_ikj_z3.total_ms, 3),
                "interchange_canon_ms": round(r_ikj_canon.total_ms, 3),
                "canon_speedup": round(canon_sp, 2),
                "interchange_exec_ms": round(r_ikj_z3.exec_ms, 3),
                "interchange_solve_ms": round(r_ikj_z3.solve_ms, 3),
                "z3_ratio_pct": round(z3_pct, 1),
                "peak_mb": round(peak_mb, 2),
                "canon_hits": r_ikj_canon.canonical_hits,
                "canon_z3_calls": r_ikj_canon.z3_calls,
                "status": r_ikj_canon.status,
            })
    print("=" * 118)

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

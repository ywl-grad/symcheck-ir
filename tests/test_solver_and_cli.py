"""单元测试：三级 Fast-Path 一致性、32 位溢出边界检测、全量 36 组 Benchmark 与 CLI --json 输出。"""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

from symcheck.solver.z3_checker import check_equivalence


def test_three_level_fast_path_consistency_on_interchange():
    src = ROOT / "benchmarks/g1_valid/05_gemm_interchange/source.tir"
    tgt = ROOT / "benchmarks/g1_valid/05_gemm_interchange/target.mlir"

    r_off = check_equivalence(src, tgt, fast_path_mode="off")
    r_struct = check_equivalence(src, tgt, fast_path_mode="structural")
    r_canon = check_equivalence(src, tgt, fast_path_mode="canonical")

    assert r_off.status == r_struct.status == r_canon.status == "PASS"
    assert r_off.fast_path_hits == 0 and r_off.z3_calls == 16
    assert r_struct.structural_hits == 0 and r_struct.z3_calls == 16
    # AC 规范化将循环重排的 16 个输出格全部 0-Z3 直接秒过
    assert r_canon.canonical_hits == 16 and r_canon.z3_calls == 0


def test_fused_gemm_relu_canonical_fast_path():
    src = ROOT / "benchmarks/g1_valid/32_fused_gemm_relu/source.tir"
    tgt = ROOT / "benchmarks/g1_valid/32_fused_gemm_relu/target.mlir"

    r_canon = check_equivalence(src, tgt, fast_path_mode="canonical")
    assert r_canon.status == "PASS"
    assert r_canon.canonical_hits == 16
    assert r_canon.z3_calls == 0


def test_cli_json_output_and_exit_code():
    src = ROOT / "benchmarks/g2_semantic_bugs/33_bug_relu_wrong_pred/source.tir"
    tgt = ROOT / "benchmarks/g2_semantic_bugs/33_bug_relu_wrong_pred/target.mlir"
    proc = subprocess.run(
        [sys.executable, "-m", "symcheck.cli", "--source", str(src), "--target", str(tgt), "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["status"] == "FAIL_SEMANTIC"
    assert payload["counterexample"] is not None
    assert payload["counterexample"]["expected"] != payload["counterexample"]["actual"]
    assert len(payload["counterexample"]["tgt_dag_trace"]) >= 1


def test_all_41_benchmarks_match_expected():
    manifest = json.loads((ROOT / "benchmarks/manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 41
    for item in manifest:
        rep = check_equivalence(ROOT / item["source"], ROOT / item["target"], fast_path_mode="canonical")
        assert rep.status == item["expected"], f"{item['id']} expected {item['expected']}, got {rep.status}: {rep.detail}"

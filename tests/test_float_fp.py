"""单元测试：IEEE-754 单精度浮点（f32）验证、整数 vs 浮点结合律对比、以及 ieee / bit_exact 口径差异。"""

from __future__ import annotations
from pathlib import Path

from symcheck.solver.z3_checker import check_equivalence


def test_i32_associativity_passes_while_f32_associativity_fails(tmp_path: Path):
    """核心对照实验：(A+B)+C -> A+(B+C) 在 i32 下经 AC 规范化 0-Z3 通过，在 f32 下被 Z3 QF_FP 抓出舍入反例。"""
    i32_src = tmp_path / "i32_add3.tir"
    i32_tgt = tmp_path / "i32_add3.mlir"
    i32_src.write_text(
        """def add3(A: T.Buffer((2, 2), "int32"), B: T.Buffer((2, 2), "int32"), C: T.Buffer((2, 2), "int32"), Out: T.Buffer((2, 2), "int32")):
    for i in range(2):
        for j in range(2):
            Out[i, j] = (A[i, j] + B[i, j]) + C[i, j]
""",
        encoding="utf-8",
    )
    i32_tgt.write_text(
        """module {
  func.func @add3(%arg0: memref<2x2xi32>, %arg1: memref<2x2xi32>, %arg2: memref<2x2xi32>, %arg3: memref<2x2xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      scf.for %j = %c0 to %c2 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<2x2xi32>
        %b = memref.load %arg1[%i, %j] : memref<2x2xi32>
        %c = memref.load %arg2[%i, %j] : memref<2x2xi32>
        %bc = arith.addi %b, %c : i32
        %v = arith.addi %a, %bc : i32
        memref.store %v, %arg3[%i, %j] : memref<2x2xi32>
      }
    }
    return
  }
}
""",
        encoding="utf-8",
    )
    rep_i32 = check_equivalence(i32_src, i32_tgt, fast_path_mode="canonical")
    assert rep_i32.status == "PASS"
    assert rep_i32.canonical_hits == 4
    assert rep_i32.z3_calls == 0

    f32_src = tmp_path / "f32_add3.tir"
    f32_tgt = tmp_path / "f32_add3.mlir"
    f32_src.write_text(
        """def fp_add3(A: T.Buffer((2, 2), "float32"), B: T.Buffer((2, 2), "float32"), C: T.Buffer((2, 2), "float32"), Out: T.Buffer((2, 2), "float32")):
    for i in range(2):
        for j in range(2):
            Out[i, j] = (A[i, j] + B[i, j]) + C[i, j]
""",
        encoding="utf-8",
    )
    f32_tgt.write_text(
        """module {
  func.func @fp_add3(%arg0: memref<2x2xf32>, %arg1: memref<2x2xf32>, %arg2: memref<2x2xf32>, %arg3: memref<2x2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      scf.for %j = %c0 to %c2 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<2x2xf32>
        %b = memref.load %arg1[%i, %j] : memref<2x2xf32>
        %c = memref.load %arg2[%i, %j] : memref<2x2xf32>
        %bc = arith.addf %b, %c : f32
        %v = arith.addf %a, %bc : f32
        memref.store %v, %arg3[%i, %j] : memref<2x2xf32>
      }
    }
    return
  }
}
""",
        encoding="utf-8",
    )
    rep_f32 = check_equivalence(f32_src, f32_tgt, fast_path_mode="canonical")
    assert rep_f32.status == "FAIL_SEMANTIC"
    assert rep_f32.canonical_hits == 0
    assert rep_f32.z3_calls == 1
    assert rep_f32.counterexample is not None
    assert rep_f32.counterexample["expected"] != rep_f32.counterexample["actual"]


def test_f32_signed_zero_ieee_vs_bit_exact(tmp_path: Path):
    """验证 +0.0 与 -0.0 在 ieee 模式下等价，在 bit_exact 模式下精确捕获符号位差异。"""
    src = tmp_path / "pos_zero.tir"
    tgt = tmp_path / "neg_zero.mlir"
    src.write_text(
        """def z(A: T.Buffer((2, 2), "float32"), C: T.Buffer((2, 2), "float32")):
    for i in range(2):
        for j in range(2):
            C[i, j] = 0.0
""",
        encoding="utf-8",
    )
    tgt.write_text(
        """module {
  func.func @z(%arg0: memref<2x2xf32>, %arg1: memref<2x2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %nz = arith.constant -0.0 : f32
    scf.for %i = %c0 to %c2 step %c1 {
      scf.for %j = %c0 to %c2 step %c1 {
        memref.store %nz, %arg1[%i, %j] : memref<2x2xf32>
      }
    }
    return
  }
}
""",
        encoding="utf-8",
    )
    rep_ieee = check_equivalence(src, tgt, fp_mode="ieee")
    assert rep_ieee.status == "PASS"

    rep_bit = check_equivalence(src, tgt, fp_mode="bit_exact")
    assert rep_bit.status == "FAIL_SEMANTIC"
    assert rep_bit.counterexample["expected"] == "0"
    assert rep_bit.counterexample["actual"] == "-0.0"

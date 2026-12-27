"""单元测试：TIR/MLIR 双前端控制流（scf.if / cmpi / select）、索引边界保护与 UNSUPPORTED 边界。"""

from __future__ import annotations
from pathlib import Path
import pytest

from symcheck.solver.z3_checker import check_equivalence


def test_scf_if_with_yield_value_equivalence(tmp_path: Path):
    """验证带返回值的 scf.if ... -> i32 { scf.yield } 与 TIR 三元表达式等价。"""
    tir = tmp_path / "abs_like.tir"
    mlir = tmp_path / "abs_like.mlir"
    tir.write_text(
        """def clamp_pos(A: T.Buffer((2, 2), "int32"), C: T.Buffer((2, 2), "int32")):
    for i in range(2):
        for j in range(2):
            v = A[i, j]
            C[i, j] = v if v >= 0 else 0 - v
""",
        encoding="utf-8",
    )
    mlir.write_text(
        """module {
  func.func @clamp_pos(%arg0: memref<2x2xi32>, %arg1: memref<2x2xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %z = arith.constant 0 : i32
    scf.for %i = %c0 to %c2 step %c1 {
      scf.for %j = %c0 to %c2 step %c1 {
        %v = memref.load %arg0[%i, %j] : memref<2x2xi32>
        %ge = arith.cmpi sge, %v, %z : i32
        %res = scf.if %ge -> (i32) {
          scf.yield %v : i32
        } else {
          %neg = arith.subi %z, %v : i32
          scf.yield %neg : i32
        }
        memref.store %res, %arg1[%i, %j] : memref<2x2xi32>
      }
    }
    return
  }
}
""",
        encoding="utf-8",
    )
    rep = check_equivalence(tir, mlir, fast_path_mode="canonical")
    assert rep.status == "PASS"
    assert rep.fast_path_hits == 4
    assert rep.z3_calls == 0


def test_combined_index_guard_and_condition(tmp_path: Path):
    """验证 TIR `if i < 3 and j < 3:` 与 MLIR `arith.andi` 组合索引条件在 scf.if 中的精确求值。"""
    tir = tmp_path / "guard.tir"
    mlir = tmp_path / "guard.mlir"
    tir.write_text(
        """def copy3(A: T.Buffer((3, 3), "int32"), C: T.Buffer((3, 3), "int32")):
    for i in range(4):
        for j in range(4):
            if i < 3 and j < 3:
                C[i, j] = A[i, j]
""",
        encoding="utf-8",
    )
    mlir.write_text(
        """module {
  func.func @copy3(%arg0: memref<3x3xi32>, %arg1: memref<3x3xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %ci = arith.cmpi slt, %i, %c3 : index
        %cj = arith.cmpi slt, %j, %c3 : index
        %ok = arith.andi %ci, %cj : i1
        scf.if %ok {
          %v = memref.load %arg0[%i, %j] : memref<3x3xi32>
          memref.store %v, %arg1[%i, %j] : memref<3x3xi32>
        }
      }
    }
    return
  }
}
""",
        encoding="utf-8",
    )
    rep = check_equivalence(tir, mlir, fast_path_mode="canonical")
    assert rep.status == "PASS"
    assert rep.total_cells == 9


def test_unsupported_float_returns_safe_status(tmp_path: Path):
    tir = tmp_path / "ok.tir"
    mlir = tmp_path / "f32.mlir"
    tir.write_text(
        """def f(A: T.Buffer((2, 2), "int32"), C: T.Buffer((2, 2), "int32")):
    for i in range(2):
        for j in range(2):
            C[i, j] = A[i, j]
""",
        encoding="utf-8",
    )
    mlir.write_text(
        """module {
  func.func @f(%arg0: memref<2x2xf32>, %arg1: memref<2x2xf32>) {
    return
  }
}
""",
        encoding="utf-8",
    )
    rep = check_equivalence(tir, mlir)
    assert rep.status == "UNSUPPORTED"

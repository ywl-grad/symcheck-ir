"""生成 28 组可读、自包含的 TIR + MLIR 评测用例（G1~G4）。"""

from __future__ import annotations
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


def tir_matadd(n: int = 4) -> str:
    return f"""def matadd(A: T.Buffer(({n}, {n}), "int32"), B: T.Buffer(({n}, {n}), "int32"), C: T.Buffer(({n}, {n}), "int32")):
    for i in range({n}):
        for j in range({n}):
            C[i, j] = A[i, j] + B[i, j]
"""


def mlir_matadd(
    n: int = 4,
    op: str = "arith.addi",
    commute: bool = False,
    stop_j: int | None = None,
    transpose_out: bool = False,
    skip_last: bool = False,
) -> str:
    sj = stop_j if stop_j is not None else n
    a_var, b_var = ("%b", "%a") if commute else ("%a", "%b")
    out_idx = "%j, %i" if transpose_out else "%i, %j"
    extra_j = sj - 1 if skip_last else sj
    return f"""module {{
  func.func @matadd(%arg0: memref<{n}x{n}xi32>, %arg1: memref<{n}x{n}xi32>, %arg2: memref<{n}x{n}xi32>) {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cN = arith.constant {n} : index
    %cM = arith.constant {extra_j} : index
    scf.for %i = %c0 to %cN step %c1 {{
      scf.for %j = %c0 to %cM step %c1 {{
        %a = memref.load %arg0[%i, %j] : memref<{n}x{n}xi32>
        %b = memref.load %arg1[%i, %j] : memref<{n}x{n}xi32>
        %v = {op} {a_var}, {b_var} : i32
        memref.store %v, %arg2[{out_idx}] : memref<{n}x{n}xi32>
      }}
    }}
    return
  }}
}}
"""


def tir_matsub(n: int = 4) -> str:
    return f"""def matsub(A: T.Buffer(({n}, {n}), "int32"), B: T.Buffer(({n}, {n}), "int32"), C: T.Buffer(({n}, {n}), "int32")):
    for i in range({n}):
        for j in range({n}):
            C[i, j] = A[i, j] - B[i, j]
"""


def tir_gemm_rect(m: int = 4, n: int = 4, k: int = 4) -> str:
    return f"""def gemm(A: T.Buffer(({m}, {k}), "int32"), B: T.Buffer(({k}, {n}), "int32"), C: T.Buffer(({m}, {n}), "int32")):
    for i in range({m}):
        for j in range({n}):
            C[i, j] = 0
            for k in range({k}):
                C[i, j] = C[i, j] + A[i, k] * B[k, j]
"""


def tir_gemm(n: int = 4) -> str:
    return tir_gemm_rect(n, n, n)


def mlir_gemm_rect(
    m: int = 4,
    n: int = 4,
    k: int = 4,
    transpose_b: bool = False,
    missing_init: bool = False,
    stop_k: int | None = None,
) -> str:
    sk = stop_k if stop_k is not None else k
    b_idx = "%j, %k" if transpose_b else "%k, %j"
    init_block = "" if missing_init else f"        memref.store %c0_i32, %arg2[%i, %j] : memref<{m}x{n}xi32>\n"
    return f"""module {{
  func.func @gemm(%arg0: memref<{m}x{k}xi32>, %arg1: memref<{k}x{n}xi32>, %arg2: memref<{m}x{n}xi32>) {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cM = arith.constant {m} : index
    %cN = arith.constant {n} : index
    %cK = arith.constant {sk} : index
    %c0_i32 = arith.constant 0 : i32
    scf.for %i = %c0 to %cM step %c1 {{
      scf.for %j = %c0 to %cN step %c1 {{
{init_block}        scf.for %k = %c0 to %cK step %c1 {{
          %c = memref.load %arg2[%i, %j] : memref<{m}x{n}xi32>
          %a = memref.load %arg0[%i, %k] : memref<{m}x{k}xi32>
          %b = memref.load %arg1[{b_idx}] : memref<{k}x{n}xi32>
          %p = arith.muli %a, %b : i32
          %s = arith.addi %c, %p : i32
          memref.store %s, %arg2[%i, %j] : memref<{m}x{n}xi32>
        }}
      }}
    }}
    return
  }}
}}
"""


def mlir_gemm_direct(n: int = 4, transpose_b: bool = False, missing_init: bool = False, stop_k: int | None = None) -> str:
    return mlir_gemm_rect(n, n, n, transpose_b=transpose_b, missing_init=missing_init, stop_k=stop_k)


def mlir_gemm_interchange_rect(m: int = 4, n: int = 4, k: int = 4) -> str:
    return f"""module {{
  func.func @gemm_ikj(%arg0: memref<{m}x{k}xi32>, %arg1: memref<{k}x{n}xi32>, %arg2: memref<{m}x{n}xi32>) {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cM = arith.constant {m} : index
    %cN = arith.constant {n} : index
    %cK = arith.constant {k} : index
    %c0_i32 = arith.constant 0 : i32
    scf.for %i = %c0 to %cM step %c1 {{
      scf.for %j = %c0 to %cN step %c1 {{
        memref.store %c0_i32, %arg2[%i, %j] : memref<{m}x{n}xi32>
      }}
    }}
    scf.for %i = %c0 to %cM step %c1 {{
      scf.for %k = %c0 to %cK step %c1 {{
        %a = memref.load %arg0[%i, %k] : memref<{m}x{k}xi32>
        scf.for %j = %c0 to %cN step %c1 {{
          %c = memref.load %arg2[%i, %j] : memref<{m}x{n}xi32>
          %b = memref.load %arg1[%k, %j] : memref<{k}x{n}xi32>
          %p = arith.muli %b, %a : i32
          %s = arith.addi %p, %c : i32
          memref.store %s, %arg2[%i, %j] : memref<{m}x{n}xi32>
        }}
      }}
    }}
    return
  }}
}}
"""


def mlir_gemm_interchange(n: int = 4) -> str:
    return mlir_gemm_interchange_rect(n, n, n)


def mlir_gemm_tiled(n: int = 4, tile: int = 2) -> str:
    return f"""module {{
  func.func @gemm_tiled(%arg0: memref<{n}x{n}xi32>, %arg1: memref<{n}x{n}xi32>, %arg2: memref<{n}x{n}xi32>) {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cT = arith.constant {tile} : index
    %cN = arith.constant {n} : index
    %c0_i32 = arith.constant 0 : i32
    scf.for %i = %c0 to %cN step %c1 {{
      scf.for %j = %c0 to %cN step %c1 {{
        memref.store %c0_i32, %arg2[%i, %j] : memref<{n}x{n}xi32>
      }}
    }}
    scf.for %bi = %c0 to %cN step %cT {{
      scf.for %bj = %c0 to %cN step %cT {{
        scf.for %bk = %c0 to %cN step %cT {{
          scf.for %ii = %c0 to %cT step %c1 {{
            %i = arith.addi %bi, %ii : index
            scf.for %jj = %c0 to %cT step %c1 {{
              %j = arith.addi %bj, %jj : index
              scf.for %kk = %c0 to %cT step %c1 {{
                %k = arith.addi %bk, %kk : index
                %c = memref.load %arg2[%i, %j] : memref<{n}x{n}xi32>
                %a = memref.load %arg0[%i, %k] : memref<{n}x{n}xi32>
                %b = memref.load %arg1[%k, %j] : memref<{n}x{n}xi32>
                %p = arith.muli %a, %b : i32
                %s = arith.addi %p, %c : i32
                memref.store %s, %arg2[%i, %j] : memref<{n}x{n}xi32>
              }}
            }}
          }}
        }}
      }}
    }}
    return
  }}
}}
"""


def write_case(group: str, cid: str, desc: str, expected: str, src_text: str, tgt_text: str, manifest: list) -> None:
    cdir = BENCH / group / cid
    cdir.mkdir(parents=True, exist_ok=True)
    src_path = cdir / "source.tir"
    tgt_path = cdir / "target.mlir"
    src_path.write_text(src_text, encoding="utf-8")
    tgt_path.write_text(tgt_text, encoding="utf-8")
    manifest.append({
        "id": cid,
        "group": group,
        "description": desc,
        "expected": expected,
        "source": str(src_path.relative_to(ROOT)),
        "target": str(tgt_path.relative_to(ROOT)),
    })


def main() -> None:
    for grp in ("g1_valid", "g2_semantic_bugs", "g3_mem_protocol", "g4_unsupported"):
        gdir = BENCH / grp
        if gdir.exists():
            shutil.rmtree(gdir)

    manifest: list[dict] = []

    # ===== G1: 合法等价变换与扩展算子 (9 cases) =====
    write_case("g1_valid", "01_matadd_direct", "4x4 矩阵加法直接降级", "PASS", tir_matadd(4), mlir_matadd(4), manifest)
    write_case("g1_valid", "02_matsub_direct", "4x4 矩阵减法直接降级", "PASS", tir_matsub(4), mlir_matadd(4, op="arith.subi"), manifest)
    write_case("g1_valid", "03_matadd_commute", "4x4 矩阵加法交换律重排 (A+B -> B+A)", "PASS", tir_matadd(4), mlir_matadd(4, commute=True), manifest)
    write_case("g1_valid", "04_gemm_direct", "4x4 GEMM 标准三重循环降级", "PASS", tir_gemm(4), mlir_gemm_direct(4), manifest)
    write_case("g1_valid", "05_gemm_interchange", "4x4 GEMM 循环重排 (ijk -> ikj) 与乘加交换", "PASS", tir_gemm(4), mlir_gemm_interchange(4), manifest)
    write_case("g1_valid", "06_gemm_tiled", "4x4 GEMM 2x2 循环分块 (Loop Tiling)", "PASS", tir_gemm(4), mlir_gemm_tiled(4, 2), manifest)

    # 07: 位运算与移位组合 (A & B) ^ (A << 1)
    tir_bit = """def ew_bitwise(A: T.Buffer((4, 4), "int32"), B: T.Buffer((4, 4), "int32"), C: T.Buffer((4, 4), "int32")):
    for i in range(4):
        for j in range(4):
            C[i, j] = (A[i, j] & B[i, j]) ^ (A[i, j] << 1)
"""
    mlir_bit = """module {
  func.func @ew_bitwise(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c1_i32 = arith.constant 1 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %t1 = arith.andi %b, %a : i32
        %t2 = arith.shli %a, %c1_i32 : i32
        %v = arith.xori %t2, %t1 : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case("g1_valid", "07_ew_bitwise_shift", "逐元素位运算与移位组合及交换等价", "PASS", tir_bit, mlir_bit, manifest)

    # 08: 有符号极值 min(A,B) + max(A,B) == A + B（经典位向量恒等变换）
    tir_minmax = """def ew_minmax(A: T.Buffer((4, 4), "int32"), B: T.Buffer((4, 4), "int32"), C: T.Buffer((4, 4), "int32")):
    for i in range(4):
        for j in range(4):
            C[i, j] = T.min(A[i, j], B[i, j]) + T.max(A[i, j], B[i, j])
"""
    mlir_minmax = """module {
  func.func @ew_minmax(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %mn = arith.minsi %a, %b : i32
        %mx = arith.maxsi %a, %b : i32
        %v = arith.addi %mx, %mn : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case("g1_valid", "08_ew_minmax", "有符号极值算子 minsi/maxsi 交换等价", "PASS", tir_minmax, mlir_minmax, manifest)

    # 09: 非对齐尾块矩形 GEMM 6x5x7
    write_case("g1_valid", "09_gemm_non_aligned_6x5", "非对齐矩形 GEMM 6x5x7 循环重排等价", "PASS", tir_gemm_rect(6, 5, 7), mlir_gemm_interchange_rect(6, 5, 7), manifest)

    # ===== G2: 语义错误变异体 (9 cases) =====
    write_case("g2_semantic_bugs", "10_bug_add_to_sub", "算子误替换 (+ 误降级为 -)", "FAIL_SEMANTIC", tir_matadd(4), mlir_matadd(4, op="arith.subi"), manifest)
    write_case("g2_semantic_bugs", "11_bug_gemm_transpose_b", "GEMM B 矩阵转置错位 (B[k,j] -> B[j,k])", "FAIL_SEMANTIC", tir_gemm(4), mlir_gemm_direct(4, transpose_b=True), manifest)
    write_case("g2_semantic_bugs", "12_bug_gemm_missing_init", "GEMM 累加初始化漏清零", "FAIL_SEMANTIC", tir_gemm(4), mlir_gemm_direct(4, missing_init=True), manifest)
    write_case("g2_semantic_bugs", "13_bug_loop_off_by_one", "循环边界 off-by-one (少算最后一列)", "FAIL_SEMANTIC", tir_matadd(4), mlir_matadd(4, skip_last=True), manifest)
    write_case("g2_semantic_bugs", "14_bug_output_transposed", "输出索引写反 (C[i,j] -> C[j,i])", "FAIL_SEMANTIC", tir_matadd(4), mlir_matadd(4, transpose_out=True), manifest)

    tir_scale = """def scale_add(A: T.Buffer((4, 4), "int32"), B: T.Buffer((4, 4), "int32"), C: T.Buffer((4, 4), "int32")):
    for i in range(4):
        for j in range(4):
            C[i, j] = A[i, j] * 2 + B[i, j]
"""
    mlir_scale_bug = """module {
  func.func @scale_add(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c3 = arith.constant 3 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %p = arith.muli %a, %c3 : i32
        %s = arith.addi %p, %b : i32
        memref.store %s, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case("g2_semantic_bugs", "15_bug_wrong_scale_const", "常量折叠系数错误 (2*A+B 误为 3*A+B)", "FAIL_SEMANTIC", tir_scale, mlir_scale_bug, manifest)
    write_case("g2_semantic_bugs", "16_bug_gemm_k_truncated", "GEMM 归约维度 K 截断 (少累加最后一项)", "FAIL_SEMANTIC", tir_gemm(4), mlir_gemm_direct(4, stop_k=3), manifest)

    tir_dist = """def dist_expr(A: T.Buffer((4, 4), "int32"), B: T.Buffer((4, 4), "int32"), C: T.Buffer((4, 4), "int32")):
    for i in range(4):
        for j in range(4):
            C[i, j] = (A[i, j] + B[i, j]) * 2
"""
    mlir_dist_bug = """module {
  func.func @dist_expr(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c2 = arith.constant 2 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %p = arith.muli %a, %c2 : i32
        %s = arith.addi %p, %b : i32
        memref.store %s, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case("g2_semantic_bugs", "17_bug_distributive_error", "代数重写错误 ((A+B)*2 误降级为 A*2+B)", "FAIL_SEMANTIC", tir_dist, mlir_dist_bug, manifest)

    # 18: 减法操作数反序 (A - B 误降级为 B - A)
    write_case("g2_semantic_bugs", "18_bug_sub_operand_order", "减法操作数反序 (A-B 误降级为 B-A)", "FAIL_SEMANTIC", tir_matsub(4), mlir_matadd(4, op="arith.subi", commute=True), manifest)

    # ===== G3: 内存与协议违规 (6 cases) =====
    mlir_oob = """module {
  func.func @oob_read(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %jp1 = arith.addi %j, %c1 : index
        %a = memref.load %arg0[%i, %jp1] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %v = arith.addi %a, %b : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case("g3_mem_protocol", "19_mem_oob_read", "数组越界读取 (A[i, j+1] 超出列边界)", "FAIL_MEMORY", tir_matadd(4), mlir_oob, manifest)

    mlir_uninit = """module {
  func.func @uninit_read(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %tmp = memref.alloc() : memref<4x4xi32>
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %t = memref.load %tmp[%i, %j] : memref<4x4xi32>
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %v = arith.addi %t, %a : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case("g3_mem_protocol", "20_mem_uninit_read", "未初始化局部缓冲区读取 (memref.alloc)", "FAIL_MEMORY", tir_matadd(4), mlir_uninit, manifest)

    mlir_uaf = """module {
  func.func @uaf_read(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %tmp = memref.alloc() : memref<4x4xi32>
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        memref.store %a, %tmp[%i, %j] : memref<4x4xi32>
      }
    }
    memref.dealloc %tmp : memref<4x4xi32>
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %t = memref.load %tmp[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %v = arith.addi %t, %b : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case("g3_mem_protocol", "21_mem_uaf_read", "局部缓冲区释放后读取 (USE_AFTER_FREE)", "FAIL_MEMORY", tir_matadd(4), mlir_uaf, manifest)

    tir_proto_ok = """def accel_add(A: T.Buffer((4, 4), "int32"), B: T.Buffer((4, 4), "int32"), C: T.Buffer((4, 4), "int32")):
    T.accel_config()
    for i in range(4):
        for j in range(4):
            T.accel_compute()
            C[i, j] = A[i, j] + B[i, j]
    T.accel_release()
"""
    mlir_missing_rel = """module {
  func.func @accel_add(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    "accel.config"() : () -> ()
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        "accel.compute"() : () -> ()
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %v = arith.addi %a, %b : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case("g3_mem_protocol", "22_proto_missing_release", "硬件协议违规：缺少 accel.release 导致资源泄漏", "FAIL_PROTOCOL", tir_proto_ok, mlir_missing_rel, manifest)

    mlir_no_cfg = """module {
  func.func @accel_add(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        "accel.compute"() : () -> ()
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %v = arith.addi %a, %b : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    "accel.release"() : () -> ()
    return
  }
}
"""
    write_case("g3_mem_protocol", "23_proto_compute_no_config", "硬件协议违规：未 config 即执行 accel.compute", "FAIL_PROTOCOL", tir_proto_ok, mlir_no_cfg, manifest)

    mlir_dbl_cfg = """module {
  func.func @accel_add(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    "accel.config"() : () -> ()
    "accel.config"() : () -> ()
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        "accel.compute"() : () -> ()
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %v = arith.addi %a, %b : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    "accel.release"() : () -> ()
    return
  }
}
"""
    write_case("g3_mem_protocol", "24_proto_double_config", "硬件协议违规：重复执行 accel.config", "FAIL_PROTOCOL", tir_proto_ok, mlir_dbl_cfg, manifest)

    # ===== G4: 边界与未支持构造 (4 cases) =====
    mlir_linalg = """module {
  func.func @linalg_mm(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    "linalg.matmul"(%arg0, %arg1, %arg2) : (memref<4x4xi32>, memref<4x4xi32>, memref<4x4xi32>) -> ()
    return
  }
}
"""
    write_case("g4_unsupported", "25_unsup_linalg_matmul", "未展开的高层算子 linalg.matmul", "UNSUPPORTED", tir_gemm(4), mlir_linalg, manifest)

    mlir_dyn = """module {
  func.func @dyn_add(%arg0: memref<?x?xi32>, %arg1: memref<?x?xi32>, %arg2: memref<?x?xi32>) {
    return
  }
}
"""
    write_case("g4_unsupported", "26_unsup_dynamic_shape", "动态未知维度 memref<?x?xi32>", "UNSUPPORTED", tir_matadd(4), mlir_dyn, manifest)

    mlir_f64 = """module {
  func.func @float64_add(%arg0: memref<4x4xf64>, %arg1: memref<4x4xf64>, %arg2: memref<4x4xf64>) {
    return
  }
}
"""
    write_case("g4_unsupported", "27_unsup_float_type", "未建模的双精度浮点类型 f64", "UNSUPPORTED", tir_matadd(4), mlir_f64, manifest)

    mlir_while = """module {
  func.func @while_loop(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    "scf.while"() : () -> ()
    return
  }
}
"""
    write_case("g4_unsupported", "28_unsup_scf_while", "未支持的动态控制流 scf.while", "UNSUPPORTED", tir_matadd(4), mlir_while, manifest)

    # ===== v3.0 扩展：控制流（scf.if / cmpi / select）、非对齐尾块保护与融合算子 (8 cases, 共 36 组) =====
    tir_relu = """def relu(A: T.Buffer((4, 4), "int32"), C: T.Buffer((4, 4), "int32")):
    for i in range(4):
        for j in range(4):
            C[i, j] = A[i, j] if A[i, j] > 0 else 0
"""
    mlir_relu = """module {
  func.func @relu(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %z = arith.constant 0 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %cond = arith.cmpi sgt, %a, %z : i32
        %v = arith.select %cond, %a, %z : i32
        memref.store %v, %arg1[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case("g1_valid", "29_ew_relu_select", "ReLU 激活降级 (arith.cmpi sgt + arith.select)", "PASS", tir_relu, mlir_relu, manifest)

    tir_clamp = """def clamp(A: T.Buffer((4, 4), "int32"), C: T.Buffer((4, 4), "int32")):
    for i in range(4):
        for j in range(4):
            if A[i, j] < 0:
                C[i, j] = 0
            else:
                if A[i, j] > 10:
                    C[i, j] = 10
                else:
                    C[i, j] = A[i, j]
"""
    mlir_clamp = """module {
  func.func @clamp(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %z = arith.constant 0 : i32
    %ten = arith.constant 10 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %lt0 = arith.cmpi slt, %a, %z : i32
        scf.if %lt0 {
          memref.store %z, %arg1[%i, %j] : memref<4x4xi32>
        } else {
          %gt10 = arith.cmpi sgt, %a, %ten : i32
          scf.if %gt10 {
            memref.store %ten, %arg1[%i, %j] : memref<4x4xi32>
          } else {
            memref.store %a, %arg1[%i, %j] : memref<4x4xi32>
          }
        }
      }
    }
    return
  }
}
"""
    write_case("g1_valid", "30_ew_clamp_if", "嵌套 scf.if 数据条件分支截断 Clamp [0, 10]", "PASS", tir_clamp, mlir_clamp, manifest)

    def mlir_gemm_tiled_guarded_5x5(bound_i: int = 5, pred: str = "slt") -> str:
        return f"""module {{
  func.func @gemm_tiled_5x5(%arg0: memref<5x5xi32>, %arg1: memref<5x5xi32>, %arg2: memref<5x5xi32>) {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c5 = arith.constant 5 : index
    %cB = arith.constant {bound_i} : index
    %c6 = arith.constant 6 : index
    %z = arith.constant 0 : i32
    scf.for %i = %c0 to %c5 step %c1 {{
      scf.for %j = %c0 to %c5 step %c1 {{
        memref.store %z, %arg2[%i, %j] : memref<5x5xi32>
      }}
    }}
    scf.for %bi = %c0 to %c6 step %c2 {{
      scf.for %bj = %c0 to %c6 step %c2 {{
        scf.for %bk = %c0 to %c6 step %c2 {{
          scf.for %ii = %c0 to %c2 step %c1 {{
            %i = arith.addi %bi, %ii : index
            %ci = arith.cmpi {pred}, %i, %cB : index
            scf.if %ci {{
              scf.for %jj = %c0 to %c2 step %c1 {{
                %j = arith.addi %bj, %jj : index
                %cj = arith.cmpi {pred}, %j, %cB : index
                scf.if %cj {{
                  scf.for %kk = %c0 to %c2 step %c1 {{
                    %k = arith.addi %bk, %kk : index
                    %ck = arith.cmpi slt, %k, %c5 : index
                    scf.if %ck {{
                      %c = memref.load %arg2[%i, %j] : memref<5x5xi32>
                      %a = memref.load %arg0[%i, %k] : memref<5x5xi32>
                      %b = memref.load %arg1[%k, %j] : memref<5x5xi32>
                      %p = arith.muli %a, %b : i32
                      %s = arith.addi %c, %p : i32
                      memref.store %s, %arg2[%i, %j] : memref<5x5xi32>
                    }}
                  }}
                }}
              }}
            }}
          }}
        }}
      }}
    }}
    return
  }}
}}
"""

    write_case(
        "g1_valid",
        "31_gemm_tiled_guarded_5x5",
        "非对齐 5x5 GEMM 2x2 分块 + scf.if 尾块边界保护",
        "PASS",
        tir_gemm(5),
        mlir_gemm_tiled_guarded_5x5(bound_i=5, pred="slt"),
        manifest,
    )

    tir_fused_gemm_relu = """def fused_gemm_relu(A: T.Buffer((4, 4), "int32"), B: T.Buffer((4, 4), "int32"), C: T.Buffer((4, 4), "int32")):
    for i in range(4):
        for j in range(4):
            C[i, j] = 0
            for k in range(4):
                C[i, j] = C[i, j] + A[i, k] * B[k, j]
            val = C[i, j]
            C[i, j] = val if val > 0 else 0
"""
    mlir_fused_gemm_relu = """module {
  func.func @fused_gemm_relu(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %z = arith.constant 0 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        memref.store %z, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %k = %c0 to %c4 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          %c = memref.load %arg2[%i, %j] : memref<4x4xi32>
          %a = memref.load %arg0[%i, %k] : memref<4x4xi32>
          %b = memref.load %arg1[%k, %j] : memref<4x4xi32>
          %p = arith.muli %b, %a : i32
          %s = arith.addi %p, %c : i32
          memref.store %s, %arg2[%i, %j] : memref<4x4xi32>
        }
      }
    }
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %v = memref.load %arg2[%i, %j] : memref<4x4xi32>
        %pos = arith.cmpi sgt, %v, %z : i32
        %out = arith.select %pos, %v, %z : i32
        memref.store %out, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
"""
    write_case(
        "g1_valid",
        "32_fused_gemm_relu",
        "融合算子 Fused GEMM(ikj 重排+交换) + ReLU",
        "PASS",
        tir_fused_gemm_relu,
        mlir_fused_gemm_relu,
        manifest,
    )

    mlir_relu_wrong_pred = mlir_relu.replace("arith.cmpi sgt", "arith.cmpi slt")
    write_case(
        "g2_semantic_bugs",
        "33_bug_relu_wrong_pred",
        "ReLU 比较谓词误降级 (sgt -> slt)",
        "FAIL_SEMANTIC",
        tir_relu,
        mlir_relu_wrong_pred,
        manifest,
    )

    write_case(
        "g2_semantic_bugs",
        "34_bug_tiled_guard_off_by_one",
        "非对齐分块尾块保护边界少 1 (< 5 误作 < 4)",
        "FAIL_SEMANTIC",
        tir_gemm(5),
        mlir_gemm_tiled_guarded_5x5(bound_i=4, pred="slt"),
        manifest,
    )

    mlir_select_swap = mlir_relu.replace("arith.select %cond, %a, %z", "arith.select %cond, %z, %a")
    write_case(
        "g2_semantic_bugs",
        "35_bug_select_branch_swap",
        "arith.select 真假分支操作数写反",
        "FAIL_SEMANTIC",
        tir_relu,
        mlir_select_swap,
        manifest,
    )

    write_case(
        "g3_mem_protocol",
        "36_mem_guard_oob_le",
        "非对齐分块边界保护误用 <= 5 导致尾块数组越界",
        "FAIL_MEMORY",
        tir_gemm(5),
        mlir_gemm_tiled_guarded_5x5(bound_i=5, pred="sle"),
        manifest,
    )

    # ===== IEEE-754 单精度浮点 (f32) 扩展用例 (5 cases, 共 41 组) =====
    tir_fp_add = """def fp_add(A: T.Buffer((2, 2), "float32"), B: T.Buffer((2, 2), "float32"), C: T.Buffer((2, 2), "float32")):
    for i in range(2):
        for j in range(2):
            C[i, j] = A[i, j] + B[i, j]
"""
    mlir_fp_add = """module {
  func.func @fp_add(%arg0: memref<2x2xf32>, %arg1: memref<2x2xf32>, %arg2: memref<2x2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      scf.for %j = %c0 to %c2 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<2x2xf32>
        %b = memref.load %arg1[%i, %j] : memref<2x2xf32>
        %v = arith.addf %a, %b : f32
        memref.store %v, %arg2[%i, %j] : memref<2x2xf32>
      }
    }
    return
  }
}
"""
    write_case("g1_valid", "37_fp32_matadd_direct", "f32 单精度浮点矩阵加法直译", "PASS", tir_fp_add, mlir_fp_add, manifest)

    mlir_fp_add_comm = mlir_fp_add.replace("arith.addf %a, %b", "arith.addf %b, %a")
    write_case("g1_valid", "38_fp32_matadd_commute", "f32 浮点加法交换律 (A+B -> B+A, Canon-FP)", "PASS", tir_fp_add, mlir_fp_add_comm, manifest)

    tir_fp_relu = """def fp_relu(A: T.Buffer((2, 2), "float32"), C: T.Buffer((2, 2), "float32")):
    for i in range(2):
        for j in range(2):
            C[i, j] = A[i, j] if A[i, j] > 0.0 else 0.0
"""
    mlir_fp_relu = """module {
  func.func @fp_relu(%arg0: memref<2x2xf32>, %arg1: memref<2x2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %z = arith.constant 0.0 : f32
    scf.for %i = %c0 to %c2 step %c1 {
      scf.for %j = %c0 to %c2 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<2x2xf32>
        %cond = arith.cmpf ogt, %a, %z : f32
        %v = arith.select %cond, %a, %z : f32
        memref.store %v, %arg1[%i, %j] : memref<2x2xf32>
      }
    }
    return
  }
}
"""
    write_case("g1_valid", "39_fp32_relu_cmpf", "f32 浮点 ReLU 激活 (arith.cmpf ogt + select)", "PASS", tir_fp_relu, mlir_fp_relu, manifest)

    tir_fp_assoc = """def fp_add3(A: T.Buffer((2, 2), "float32"), B: T.Buffer((2, 2), "float32"), C: T.Buffer((2, 2), "float32"), Out: T.Buffer((2, 2), "float32")):
    for i in range(2):
        for j in range(2):
            Out[i, j] = (A[i, j] + B[i, j]) + C[i, j]
"""
    mlir_fp_reassoc = """module {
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
"""
    write_case(
        "g2_semantic_bugs",
        "40_bug_fp32_assoc_reassoc",
        "f32 非法结合律重排 ((A+B)+C -> A+(B+C)) 舍入不等价",
        "FAIL_SEMANTIC",
        tir_fp_assoc,
        mlir_fp_reassoc,
        manifest,
    )

    mlir_fp_add_to_sub = mlir_fp_add.replace("arith.addf", "arith.subf")
    write_case(
        "g2_semantic_bugs",
        "41_bug_fp32_add_to_sub",
        "f32 浮点算子误替换 (addf -> subf)",
        "FAIL_SEMANTIC",
        tir_fp_add,
        mlir_fp_add_to_sub,
        manifest,
    )

    (BENCH / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已生成 {len(manifest)} 组评测用例至 {BENCH}")


if __name__ == "__main__":
    main()

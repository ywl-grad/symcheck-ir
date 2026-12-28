"""按需位精确 SMT 等价性校验器（三级快速路径 + Z3 QF_BV / QF_FP + 最小反例与 DAG 中间求值链定位）。"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, Optional, Union

import z3

from symcheck.core.errors import (
    MemoryViolationError,
    ProtocolViolationError,
    UnsupportedConstructError,
)
from symcheck.core.executor import ExecutionResult, execute
from symcheck.core.expr_graph import ExprGraph, ExprNode, bits_to_f32, format_f32
from symcheck.frontends.mlir_frontend import parse_mlir
from symcheck.frontends.tir_frontend import parse_tir


_F32_SORT = z3.Float32()


@dataclass
class CheckReport:
    status: str  # PASS | FAIL_SEMANTIC | FAIL_MEMORY | FAIL_PROTOCOL | UNSUPPORTED | UNKNOWN
    detail: str
    total_cells: int = 0
    fast_path_hits: int = 0
    structural_hits: int = 0
    canonical_hits: int = 0
    z3_calls: int = 0
    dag_nodes_c00: int = 0
    fast_path_mode: str = "canonical"
    fp_mode: str = "ieee"
    parse_ms: float = 0.0
    exec_ms: float = 0.0
    solve_ms: float = 0.0
    total_ms: float = 0.0
    location: Optional[str] = None
    counterexample: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return {
            "status": self.status,
            "detail": self.detail,
            "total_cells": self.total_cells,
            "fast_path_mode": self.fast_path_mode,
            "fp_mode": self.fp_mode,
            "fast_path_hits": self.fast_path_hits,
            "structural_hits": self.structural_hits,
            "canonical_hits": self.canonical_hits,
            "z3_calls": self.z3_calls,
            "dag_nodes_c00": self.dag_nodes_c00,
            "parse_ms": round(self.parse_ms, 3),
            "exec_ms": round(self.exec_ms, 3),
            "solve_ms": round(self.solve_ms, 3),
            "total_ms": round(self.total_ms, 3),
            "location": self.location,
            "counterexample": self.counterexample,
        }


def _bv_to_f32(bv: z3.BitVecRef) -> z3.FPRef:
    return z3.fpBVToFP(bv, _F32_SORT)


def _f32_to_bv(fp: z3.FPRef) -> z3.BitVecRef:
    return z3.fpToIEEEBV(fp)


def _fp_diff_constraint(s_bv: z3.BitVecRef, t_bv: z3.BitVecRef, fp_mode: str) -> z3.BoolRef:
    if fp_mode == "bit_exact":
        return z3.Distinct(s_bv, t_bv)
    s_fp = _bv_to_f32(s_bv)
    t_fp = _bv_to_f32(t_bv)
    same = z3.Or(z3.And(z3.fpIsNaN(s_fp), z3.fpIsNaN(t_fp)), z3.fpEQ(s_fp, t_fp))
    return z3.Not(same)


def _translate_graph(
    graph: ExprGraph,
    sym_vars: Dict[str, z3.BitVecRef],
    sym_dtypes: Dict[str, str],
) -> Dict[int, Union[z3.BitVecRef, z3.BoolRef]]:
    vals: Dict[int, Union[z3.BitVecRef, z3.BoolRef]] = {}
    for node in graph.nodes:
        if node.op == "sym":
            slot = str(node.value)
            if slot not in sym_vars:
                sym_vars[slot] = z3.BitVec(slot, node.bits)
                sym_dtypes[slot] = node.dtype
            vals[node.id] = sym_vars[slot]
        elif node.op == "const":
            if node.bits == 1:
                vals[node.id] = z3.BoolVal(bool(node.value))
            else:
                vals[node.id] = z3.BitVecVal(int(node.value), node.bits)
        elif node.op == "bv_ite":
            cond = vals[node.operands[0]]
            tv = vals[node.operands[1]]
            fv = vals[node.operands[2]]
            vals[node.id] = z3.If(cond, tv, fv)
        elif node.op.startswith("fcmp_"):
            pred = node.op[5:]
            lf = _bv_to_f32(vals[node.operands[0]])
            rf = _bv_to_f32(vals[node.operands[1]])
            if pred == "oeq":
                vals[node.id] = z3.fpEQ(lf, rf)
            elif pred == "one":
                vals[node.id] = z3.And(z3.Not(z3.fpIsNaN(lf)), z3.Not(z3.fpIsNaN(rf)), z3.Not(z3.fpEQ(lf, rf)))
            elif pred == "ogt":
                vals[node.id] = z3.fpGT(lf, rf)
            elif pred == "oge":
                vals[node.id] = z3.fpGEQ(lf, rf)
            elif pred == "olt":
                vals[node.id] = z3.fpLT(lf, rf)
            elif pred == "ole":
                vals[node.id] = z3.fpLEQ(lf, rf)
            else:
                raise ValueError(f"未知浮点比较谓词: {pred}")
        elif node.op.startswith("cmp_"):
            pred = node.op[4:]
            lhs = vals[node.operands[0]]
            rhs = vals[node.operands[1]]
            if pred == "eq":
                vals[node.id] = lhs == rhs
            elif pred == "ne":
                vals[node.id] = lhs != rhs
            elif pred == "slt":
                vals[node.id] = lhs < rhs
            elif pred == "sle":
                vals[node.id] = lhs <= rhs
            elif pred == "sgt":
                vals[node.id] = lhs > rhs
            elif pred == "sge":
                vals[node.id] = lhs >= rhs
            elif pred == "ult":
                vals[node.id] = z3.ULT(lhs, rhs)
            elif pred == "ule":
                vals[node.id] = z3.ULE(lhs, rhs)
            elif pred == "ugt":
                vals[node.id] = z3.UGT(lhs, rhs)
            elif pred == "uge":
                vals[node.id] = z3.UGE(lhs, rhs)
            else:
                raise ValueError(f"未知比较谓词: {pred}")
        elif node.op in ("fp_add", "fp_sub", "fp_mul"):
            lf = _bv_to_f32(vals[node.operands[0]])
            rf = _bv_to_f32(vals[node.operands[1]])
            if node.op == "fp_add":
                vals[node.id] = _f32_to_bv(z3.fpAdd(z3.RNE(), lf, rf))
            elif node.op == "fp_sub":
                vals[node.id] = _f32_to_bv(z3.fpSub(z3.RNE(), lf, rf))
            elif node.op == "fp_mul":
                vals[node.id] = _f32_to_bv(z3.fpMul(z3.RNE(), lf, rf))
        else:
            lhs = vals[node.operands[0]]
            rhs = vals[node.operands[1]]
            if node.op == "bv_add":
                vals[node.id] = lhs + rhs
            elif node.op == "bv_sub":
                vals[node.id] = lhs - rhs
            elif node.op == "bv_mul":
                vals[node.id] = lhs * rhs
            elif node.op == "bv_and":
                vals[node.id] = lhs & rhs
            elif node.op == "bv_or":
                vals[node.id] = lhs | rhs
            elif node.op == "bv_xor":
                vals[node.id] = lhs ^ rhs
            elif node.op == "bv_shl":
                vals[node.id] = lhs << rhs
            elif node.op == "bv_ashr":
                vals[node.id] = lhs >> rhs
            elif node.op == "bv_lshr":
                vals[node.id] = z3.LShR(lhs, rhs)
            elif node.op == "bv_smin":
                vals[node.id] = z3.If(lhs <= rhs, lhs, rhs)
            elif node.op == "bv_smax":
                vals[node.id] = z3.If(lhs >= rhs, lhs, rhs)
            else:
                raise ValueError(f"未知位向量节点操作: {node.op}")
    return vals


def _find_minimal_int_model(
    s_expr: z3.BitVecRef,
    t_expr: z3.BitVecRef,
    sym_vars: Dict[str, z3.BitVecRef],
    fallback_model: z3.ModelRef,
    timeout_ms: int = 800,
) -> z3.ModelRef:
    """优先寻找小非负整数反例（0..3），再退回有符号小整数（-3..3），使反例直观易读。"""
    for signed_range in (False, True):
        small_solver = z3.SolverFor("QF_BV")
        small_solver.set(timeout=timeout_ms)
        small_solver.add(s_expr != t_expr)
        for var in sym_vars.values():
            if signed_range:
                small_solver.add(var >= z3.BitVecVal(-3, var.size()), var <= z3.BitVecVal(3, var.size()))
            else:
                small_solver.add(z3.UGE(var, 0), z3.ULE(var, 3))
        if small_solver.check() == z3.sat:
            return small_solver.model()
    return fallback_model


def _find_finite_fp_model(
    diff_cond: z3.BoolRef,
    sym_vars: Dict[str, z3.BitVecRef],
    sym_dtypes: Dict[str, str],
    fallback_model: z3.ModelRef,
    timeout_ms: int = 1200,
) -> z3.ModelRef:
    """对于浮点不等价反例，优先寻找有限非 NaN / 非 Inf 的常规浮点输入。"""
    s = z3.SolverFor("QF_FP")
    s.set(timeout=timeout_ms)
    s.add(diff_cond)
    for k, var in sym_vars.items():
        if sym_dtypes.get(k) == "f32":
            fp_v = _bv_to_f32(var)
            s.add(z3.Not(z3.fpIsNaN(fp_v)), z3.Not(z3.fpIsInf(fp_v)))
    if s.check() == z3.sat:
        return s.model()
    return fallback_model


def check_equivalence(
    source_path: Path,
    target_path: Path,
    *,
    use_fast_path: Optional[bool] = None,
    fast_path_mode: str = "canonical",
    fp_mode: str = "ieee",
    timeout_ms: int = 5000,
) -> CheckReport:
    """
    执行跨 IR 翻译验证。
    fast_path_mode: "off" | "structural" | "canonical"
    fp_mode: "ieee"（+0.0==-0.0 且双 NaN 等价） | "bit_exact"（逐比特一致）
    """
    if use_fast_path is False:
        mode = "off"
    elif use_fast_path is True and fast_path_mode == "off":
        mode = "canonical"
    else:
        mode = fast_path_mode

    if mode not in ("off", "structural", "canonical"):
        raise ValueError(f"未知 fast_path_mode: {mode}")
    if fp_mode not in ("ieee", "bit_exact"):
        raise ValueError(f"未知 fp_mode: {fp_mode}")

    t0 = time.perf_counter()

    # 1. 双前端解析
    try:
        src_prog = parse_tir(source_path) if source_path.suffix == ".tir" else parse_mlir(source_path)
        tgt_prog = parse_mlir(target_path) if target_path.suffix == ".mlir" else parse_tir(target_path)
    except UnsupportedConstructError as exc:
        dt = (time.perf_counter() - t0) * 1000
        return CheckReport(
            status="UNSUPPORTED",
            detail=exc.message,
            fast_path_mode=mode,
            fp_mode=fp_mode,
            parse_ms=dt,
            total_ms=dt,
            location=str(exc.origin) if exc.origin else None,
        )
    t1 = time.perf_counter()

    if len(src_prog.arg_buffers) != len(tgt_prog.arg_buffers):
        dt = (time.perf_counter() - t0) * 1000
        return CheckReport(
            status="FAIL_SEMANTIC",
            detail=f"参数个数不匹配: 源 {len(src_prog.arg_buffers)} vs 目标 {len(tgt_prog.arg_buffers)}",
            fast_path_mode=mode,
            fp_mode=fp_mode,
            parse_ms=(t1 - t0) * 1000,
            total_ms=dt,
        )
    for idx, (sb, tb) in enumerate(zip(src_prog.arg_buffers, tgt_prog.arg_buffers)):
        if sb.shape != tb.shape or sb.bits != tb.bits or sb.dtype != tb.dtype:
            dt = (time.perf_counter() - t0) * 1000
            return CheckReport(
                status="FAIL_SEMANTIC",
                detail=f"参数 {idx} 形状或类型不匹配: {sb.shape}/{sb.dtype} vs {tb.shape}/{tb.dtype}",
                fast_path_mode=mode,
                fp_mode=fp_mode,
                parse_ms=(t1 - t0) * 1000,
                total_ms=dt,
            )

    # 2. 混合具体-符号执行（同步进行内存安全与协议状态机检查）
    try:
        src_res: ExecutionResult = execute(src_prog)
        tgt_res: ExecutionResult = execute(tgt_prog)
    except MemoryViolationError as exc:
        t2 = time.perf_counter()
        return CheckReport(
            status="FAIL_MEMORY",
            detail=f"[{exc.code}] {exc.message}",
            fast_path_mode=mode,
            fp_mode=fp_mode,
            parse_ms=(t1 - t0) * 1000,
            exec_ms=(t2 - t1) * 1000,
            total_ms=(t2 - t0) * 1000,
            location=str(exc.origin) if exc.origin else None,
        )
    except ProtocolViolationError as exc:
        t2 = time.perf_counter()
        return CheckReport(
            status="FAIL_PROTOCOL",
            detail=f"[{exc.code}] {exc.message}",
            fast_path_mode=mode,
            fp_mode=fp_mode,
            parse_ms=(t1 - t0) * 1000,
            exec_ms=(t2 - t1) * 1000,
            total_ms=(t2 - t0) * 1000,
            location=str(exc.origin) if exc.origin else None,
        )
    t2 = time.perf_counter()

    # 3. 三级按需等价性校验（Structural Fast-Path -> AC/C Canonical Fast-Path -> Z3 QF_BV / QF_FP）
    cells = sorted(src_res.outputs.keys())
    dag_nodes_c00 = tgt_res.graph.count_subgraph_nodes(tgt_res.outputs[cells[0]]) if cells else 0
    structural_hits = 0
    canonical_hits = 0
    z3_calls = 0

    is_fp_case = src_res.graph.has_float_nodes() or tgt_res.graph.has_float_nodes()
    solver_logic = "QF_FP" if is_fp_case else "QF_BV"

    sym_vars: Dict[str, z3.BitVecRef] = {}
    sym_dtypes: Dict[str, str] = {}
    src_z3_cache: Optional[Dict[int, Union[z3.BitVecRef, z3.BoolRef]]] = None
    tgt_z3_cache: Optional[Dict[int, Union[z3.BitVecRef, z3.BoolRef]]] = None

    for cell in cells:
        s_node: ExprNode = src_res.outputs[cell]
        t_node: ExprNode = tgt_res.outputs[cell]

        if mode in ("structural", "canonical") and s_node.signature == t_node.signature:
            structural_hits += 1
            continue

        # 注意：bit_exact 模式下浮点交换律在 NaN payload 上可能逐比特不同，因此仅在 ieee 模式或整型节点启用 canonical
        if mode == "canonical" and (not is_fp_case or fp_mode == "ieee"):
            if src_res.graph.canonical_signature(s_node) == tgt_res.graph.canonical_signature(t_node):
                canonical_hits += 1
                continue

        if src_z3_cache is None:
            src_z3_cache = _translate_graph(src_res.graph, sym_vars, sym_dtypes)
            tgt_z3_cache = _translate_graph(tgt_res.graph, sym_vars, sym_dtypes)

        z3_calls += 1
        s_bv = src_z3_cache[s_node.id]
        t_bv = tgt_z3_cache[t_node.id]

        solver = z3.SolverFor(solver_logic)
        solver.set(timeout=timeout_ms)
        if s_node.dtype == "f32" or t_node.dtype == "f32":
            diff_cond = _fp_diff_constraint(s_bv, t_bv, fp_mode)
        else:
            diff_cond = z3.Distinct(s_bv, t_bv)
        solver.add(diff_cond)
        res = solver.check()

        if res == z3.sat:
            if is_fp_case:
                model = _find_finite_fp_model(diff_cond, sym_vars, sym_dtypes, solver.model())
            else:
                model = _find_minimal_int_model(s_bv, t_bv, sym_vars, solver.model())

            exp_raw = model.eval(s_bv, model_completion=True).as_long()
            act_raw = model.eval(t_bv, model_completion=True).as_long()
            if s_node.dtype == "f32":
                exp_val: Union[int, str] = format_f32(bits_to_f32(exp_raw))
                act_val: Union[int, str] = format_f32(bits_to_f32(act_raw))
            else:
                exp_val = model.eval(s_bv, model_completion=True).as_signed_long()
                act_val = model.eval(t_bv, model_completion=True).as_signed_long()

            all_inputs_raw: Dict[str, int] = {}
            nonzero_inputs: Dict[str, Union[int, str]] = {}
            for k, v in sorted(sym_vars.items()):
                raw_bits = model.eval(v, model_completion=True).as_long()
                all_inputs_raw[k] = raw_bits
                if sym_dtypes.get(k) == "f32":
                    fval = bits_to_f32(raw_bits)
                    if raw_bits != 0:
                        nonzero_inputs[k] = format_f32(fval)
                else:
                    iv = model.eval(v, model_completion=True).as_signed_long()
                    if iv != 0:
                        nonzero_inputs[k] = iv

            src_orig = src_res.output_origins.get(cell)
            tgt_orig = tgt_res.output_origins.get(cell)
            tgt_loc = str(tgt_orig) if tgt_orig else f"{tgt_prog.source_file} (未写回)"
            src_dag_trace = src_res.graph.eval_counterexample_trace(s_node, all_inputs_raw)
            tgt_dag_trace = tgt_res.graph.eval_counterexample_trace(t_node, all_inputs_raw)
            t3 = time.perf_counter()
            return CheckReport(
                status="FAIL_SEMANTIC",
                detail=f"输出元素 C[{cell[0]},{cell[1]}] 不等价：期望 {exp_val}，实际 {act_val}",
                total_cells=len(cells),
                fast_path_hits=structural_hits + canonical_hits,
                structural_hits=structural_hits,
                canonical_hits=canonical_hits,
                z3_calls=z3_calls,
                dag_nodes_c00=dag_nodes_c00,
                fast_path_mode=mode,
                fp_mode=fp_mode,
                parse_ms=(t1 - t0) * 1000,
                exec_ms=(t2 - t1) * 1000,
                solve_ms=(t3 - t2) * 1000,
                total_ms=(t3 - t0) * 1000,
                location=tgt_loc,
                counterexample={
                    "cell": list(cell),
                    "expected": exp_val,
                    "actual": act_val,
                    "src_origin": str(src_orig) if src_orig else "unwritten",
                    "tgt_origin": tgt_loc,
                    "src_expr": src_res.graph.format_expr(s_node),
                    "tgt_expr": tgt_res.graph.format_expr(t_node),
                    "nonzero_inputs": nonzero_inputs,
                    "src_dag_trace": src_dag_trace,
                    "tgt_dag_trace": tgt_dag_trace,
                },
            )
        elif res == z3.unknown:
            reason = solver.reason_unknown()
            t3 = time.perf_counter()
            return CheckReport(
                status="UNKNOWN",
                detail=f"元素 C[{cell[0]},{cell[1]}] 求解超时或无法判定: {reason}",
                total_cells=len(cells),
                fast_path_hits=structural_hits + canonical_hits,
                structural_hits=structural_hits,
                canonical_hits=canonical_hits,
                z3_calls=z3_calls,
                dag_nodes_c00=dag_nodes_c00,
                fast_path_mode=mode,
                fp_mode=fp_mode,
                parse_ms=(t1 - t0) * 1000,
                exec_ms=(t2 - t1) * 1000,
                solve_ms=(t3 - t2) * 1000,
                total_ms=(t3 - t0) * 1000,
            )

    t3 = time.perf_counter()
    total_fp = structural_hits + canonical_hits
    return CheckReport(
        status="PASS",
        detail=(
            f"全部 {len(cells)} 个输出元素等价且内存/协议安全"
            f"（Fast-Path 命中 {total_fp} [Struct={structural_hits}, Canon={canonical_hits}]，Z3 求解 {z3_calls}）"
        ),
        total_cells=len(cells),
        fast_path_hits=total_fp,
        structural_hits=structural_hits,
        canonical_hits=canonical_hits,
        z3_calls=z3_calls,
        dag_nodes_c00=dag_nodes_c00,
        fast_path_mode=mode,
        fp_mode=fp_mode,
        parse_ms=(t1 - t0) * 1000,
        exec_ms=(t2 - t1) * 1000,
        solve_ms=(t3 - t2) * 1000,
        total_ms=(t3 - t0) * 1000,
    )

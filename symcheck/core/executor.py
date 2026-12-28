"""混合具体-符号执行器：具体展开静态循环与索引条件，符号化构建张量数据流 DAG（含 ITE 合并）。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .errors import Origin
from .expr_graph import ExprGraph, ExprNode
from .ir import (
    BinOp,
    CmpOp,
    ConstOp,
    DeallocOp,
    ForOp,
    IfOp,
    LoadOp,
    Program,
    ProtocolOp,
    SelectOp,
    Stmt,
    StoreOp,
    eval_index,
    eval_index_cond,
)
from .memory import SymbolicMemory
from .protocol import ProtocolChecker


@dataclass
class ExecutionResult:
    program: Program
    graph: ExprGraph
    memory: SymbolicMemory
    protocol: ProtocolChecker
    outputs: Dict[Tuple[int, int], ExprNode] = field(default_factory=dict)
    output_origins: Dict[Tuple[int, int], Optional[Origin]] = field(default_factory=dict)
    steps: int = 0


def _snapshot_memory(memory: SymbolicMemory) -> Dict[str, Tuple[Dict[Tuple[int, int], Optional[ExprNode]], Dict[Tuple[int, int], Origin]]]:
    snap = {}
    for name, state in memory.buffers.items():
        snap[name] = (dict(state.cells), dict(state.write_origins))
    return snap


def _restore_memory(
    memory: SymbolicMemory,
    snap: Dict[str, Tuple[Dict[Tuple[int, int], Optional[ExprNode]], Dict[Tuple[int, int], Origin]]],
) -> None:
    for name, (cells, origins) in snap.items():
        memory.buffers[name].cells = dict(cells)
        memory.buffers[name].write_origins = dict(origins)


def execute(program: Program) -> ExecutionResult:
    graph = ExprGraph()
    memory = SymbolicMemory(graph)
    protocol = ProtocolChecker()

    arg_idx = 0
    for buf in program.buffers:
        if buf.is_local:
            memory.register_buffer(buf, None)
        else:
            memory.register_buffer(buf, arg_idx)
            arg_idx += 1

    steps = 0

    def run_block(stmts: Tuple[Stmt, ...] | List[Stmt], idx_env: Dict[str, int], val_env: Dict[str, ExprNode]) -> None:
        nonlocal steps
        for stmt in stmts:
            steps += 1
            if isinstance(stmt, ConstOp):
                val_env[stmt.result] = graph.const(stmt.value, stmt.bits, stmt.origin, dtype=stmt.dtype)
            elif isinstance(stmt, LoadOp):
                r = eval_index(stmt.row, idx_env)
                c = eval_index(stmt.col, idx_env)
                val_env[stmt.result] = memory.load(stmt.buffer, r, c, stmt.origin)
            elif isinstance(stmt, StoreOp):
                r = eval_index(stmt.row, idx_env)
                c = eval_index(stmt.col, idx_env)
                memory.store(stmt.buffer, r, c, val_env[stmt.value], stmt.origin)
            elif isinstance(stmt, DeallocOp):
                memory.dealloc(stmt.buffer, stmt.origin)
            elif isinstance(stmt, BinOp):
                node = graph.binary(stmt.op, val_env[stmt.lhs], val_env[stmt.rhs], stmt.origin)
                val_env[stmt.result] = node
            elif isinstance(stmt, CmpOp):
                node = graph.cmp(stmt.pred, val_env[stmt.lhs], val_env[stmt.rhs], stmt.origin, is_float=stmt.is_float)
                val_env[stmt.result] = node
            elif isinstance(stmt, SelectOp):
                node = graph.ite(
                    val_env[stmt.cond],
                    val_env[stmt.true_val],
                    val_env[stmt.false_val],
                    stmt.origin,
                )
                val_env[stmt.result] = node
            elif isinstance(stmt, ProtocolOp):
                protocol.step(stmt.action, stmt.origin)
            elif isinstance(stmt, IfOp):
                if stmt.cond_idx is not None:
                    # 静态索引条件分支：具体求值，仅执行命中的分支（零路径爆炸）
                    taken = eval_index_cond(stmt.cond_idx, idx_env)
                    branch_body = stmt.then_body if taken else stmt.else_body
                    branch_val = dict(val_env)
                    run_block(branch_body, dict(idx_env), branch_val)
                    if stmt.result is not None:
                        yield_name = stmt.then_yield if taken else stmt.else_yield
                        assert yield_name is not None
                        val_env[stmt.result] = branch_val[yield_name]
                elif stmt.cond_val is not None:
                    # 符号数据条件分支：分别在快照上执行两路并做符号 ITE 合并
                    cond_node = val_env[stmt.cond_val]
                    base_snap = _snapshot_memory(memory)

                    then_val = dict(val_env)
                    run_block(stmt.then_body, dict(idx_env), then_val)
                    then_snap = _snapshot_memory(memory)

                    _restore_memory(memory, base_snap)
                    else_val = dict(val_env)
                    run_block(stmt.else_body, dict(idx_env), else_val)
                    else_snap = _snapshot_memory(memory)

                    # 将两路对内存的修改合并为符号 ITE 节点
                    for bname, state in memory.buffers.items():
                        base_cells, base_origs = base_snap[bname]
                        then_cells, then_origs = then_snap[bname]
                        else_cells, else_origs = else_snap[bname]
                        merged_cells: Dict[Tuple[int, int], Optional[ExprNode]] = {}
                        merged_origs: Dict[Tuple[int, int], Origin] = dict(base_origs)
                        for coord in base_cells.keys():
                            tc = then_cells[coord]
                            ec = else_cells[coord]
                            if tc is ec or (tc is not None and ec is not None and tc.id == ec.id):
                                merged_cells[coord] = tc
                                if coord in then_origs:
                                    merged_origs[coord] = then_origs[coord]
                            elif tc is not None and ec is not None:
                                merged_cells[coord] = graph.ite(cond_node, tc, ec, stmt.origin)
                                merged_origs[coord] = then_origs.get(coord, else_origs.get(coord, stmt.origin))
                            else:
                                # 若仅单分支初始化了局部变量，保留未初始化标记以防不安全读取
                                merged_cells[coord] = None
                        state.cells = merged_cells
                        state.write_origins = merged_origs

                    if stmt.result is not None:
                        assert stmt.then_yield is not None and stmt.else_yield is not None
                        val_env[stmt.result] = graph.ite(
                            cond_node,
                            then_val[stmt.then_yield],
                            else_val[stmt.else_yield],
                            stmt.origin,
                        )
                else:
                    raise ValueError(f"IfOp 缺少条件: {stmt}")
            elif isinstance(stmt, ForOp):
                start = eval_index(stmt.start, idx_env)
                stop = eval_index(stmt.stop, idx_env)
                step = eval_index(stmt.step, idx_env)
                if step <= 0:
                    raise ValueError(f"循环步长必须为正整数: {step}")
                for iv_val in range(start, stop, step):
                    child_idx = dict(idx_env)
                    child_idx[stmt.iv] = iv_val
                    child_val = dict(val_env)
                    run_block(stmt.body, child_idx, child_val)
            else:
                raise ValueError(f"未知语句类型: {stmt}")

    run_block(program.body, {}, {})
    protocol.finalize(Origin(program.source_file, 1))

    out_decl = program.output_buffer
    out_state = memory.buffers[out_decl.name]
    rows, cols = out_decl.shape
    outputs: Dict[Tuple[int, int], ExprNode] = {}
    output_origins: Dict[Tuple[int, int], Optional[Origin]] = {}
    for r in range(rows):
        for c in range(cols):
            node = out_state.cells[(r, c)]
            assert node is not None
            outputs[(r, c)] = node
            output_origins[(r, c)] = out_state.write_origins.get((r, c))

    return ExecutionResult(
        program=program,
        graph=graph,
        memory=memory,
        protocol=protocol,
        outputs=outputs,
        output_origins=output_origins,
        steps=steps,
    )

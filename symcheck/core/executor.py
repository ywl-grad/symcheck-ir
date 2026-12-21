"""混合具体-符号执行器：具体展开静态循环与索引，符号化构建张量数据流 DAG。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .errors import Origin
from .expr_graph import ExprGraph, ExprNode
from .ir import (
    BinOp,
    ConstOp,
    DeallocOp,
    ForOp,
    LoadOp,
    Program,
    ProtocolOp,
    Stmt,
    StoreOp,
    eval_index,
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
                val_env[stmt.result] = graph.const(stmt.value, stmt.bits, stmt.origin)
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
            elif isinstance(stmt, ProtocolOp):
                protocol.step(stmt.action, stmt.origin)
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

"""符号内存模型（SymbolicMemory）：追踪每格符号表达式、越界访问、未初始化读取与写回行号。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from .errors import MemoryViolationError, Origin
from .expr_graph import ExprGraph, ExprNode
from .ir import BufferDecl


@dataclass
class BufferState:
    decl: BufferDecl
    arg_index: Optional[int]  # 局部 buffer 为 None
    cells: Dict[Tuple[int, int], Optional[ExprNode]] = field(default_factory=dict)
    write_origins: Dict[Tuple[int, int], Origin] = field(default_factory=dict)


class SymbolicMemory:
    def __init__(self, graph: ExprGraph) -> None:
        self.graph = graph
        self.buffers: Dict[str, BufferState] = {}

    def register_buffer(self, decl: BufferDecl, arg_index: Optional[int]) -> None:
        rows, cols = decl.shape
        cells: Dict[Tuple[int, int], Optional[ExprNode]] = {}
        for r in range(rows):
            for c in range(cols):
                if decl.is_local:
                    # 局部缓冲区初始为未初始化（None）
                    cells[(r, c)] = None
                else:
                    slot = f"arg{arg_index}[{r},{c}]"
                    cells[(r, c)] = self.graph.sym(slot, decl.bits)
        self.buffers[decl.name] = BufferState(decl=decl, arg_index=arg_index, cells=cells)

    def _check_bounds(self, buf_name: str, row: int, col: int, origin: Origin) -> BufferState:
        if buf_name not in self.buffers:
            raise MemoryViolationError("UNKNOWN_BUFFER", f"未声明的缓冲区 {buf_name}", origin)
        bstate = self.buffers[buf_name]
        rows, cols = bstate.decl.shape
        if not (0 <= row < rows and 0 <= col < cols):
            raise MemoryViolationError(
                "OUT_OF_BOUNDS",
                f"越界访问 {buf_name}[{row}, {col}]（合法范围 0..{rows - 1}, 0..{cols - 1}）",
                origin,
            )
        return bstate

    def load(self, buf_name: str, row: int, col: int, origin: Origin) -> ExprNode:
        bstate = self._check_bounds(buf_name, row, col, origin)
        node = bstate.cells[(row, col)]
        if node is None:
            raise MemoryViolationError(
                "UNINITIALIZED_READ",
                f"读取未初始化的局部缓冲区元素 {buf_name}[{row}, {col}]",
                origin,
            )
        return node

    def store(self, buf_name: str, row: int, col: int, value: ExprNode, origin: Origin) -> None:
        bstate = self._check_bounds(buf_name, row, col, origin)
        if value.bits != bstate.decl.bits:
            raise MemoryViolationError(
                "BITWIDTH_MISMATCH",
                f"写回位宽不匹配：{buf_name} 为 i{bstate.decl.bits}，写入值为 i{value.bits}",
                origin,
            )
        bstate.cells[(row, col)] = value
        bstate.write_origins[(row, col)] = origin

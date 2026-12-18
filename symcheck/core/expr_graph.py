"""符号计算图（ExprGraph）：维护位向量 DAG、结构哈希与源码行号溯源。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .errors import Origin


@dataclass(frozen=True)
class ExprNode:
    id: int
    op: str  # "sym", "const", "bv_add", "bv_sub", "bv_mul"
    bits: int
    value: Optional[object] = None  # sym name (str) or const int
    operands: Tuple[int, ...] = ()
    origin: Optional[Origin] = None
    # 结构签名：仅依赖输入槽位坐标与运算结构，不依赖临时变量或节点编号
    signature: Tuple = ()


class ExprGraph:
    """按值哈希去重（Hash-Consing）的符号表达式 DAG。"""

    def __init__(self) -> None:
        self.nodes: List[ExprNode] = []
        self._dedup: Dict[Tuple, ExprNode] = {}

    def _intern(
        self,
        op: str,
        bits: int,
        signature: Tuple,
        value: Optional[object] = None,
        operands: Tuple[int, ...] = (),
        origin: Optional[Origin] = None,
    ) -> ExprNode:
        key = (op, bits, value, operands)
        if key in self._dedup:
            return self._dedup[key]
        node = ExprNode(
            id=len(self.nodes),
            op=op,
            bits=bits,
            value=value,
            operands=operands,
            origin=origin,
            signature=signature,
        )
        self.nodes.append(node)
        self._dedup[key] = node
        return node

    def sym(self, canonical_slot: str, bits: int = 32) -> ExprNode:
        """创建规范化符号输入节点（按参数位置与坐标命名，如 arg0[0,1]）。"""
        return self._intern("sym", bits, ("sym", bits, canonical_slot), value=canonical_slot)

    def const(self, val: int, bits: int = 32, origin: Optional[Origin] = None) -> ExprNode:
        mask = (1 << bits) - 1
        norm = val & mask
        return self._intern("const", bits, ("const", bits, norm), value=norm, origin=origin)

    def binary(self, op: str, lhs: ExprNode, rhs: ExprNode, origin: Optional[Origin] = None) -> ExprNode:
        if lhs.bits != rhs.bits:
            raise ValueError(f"位宽不匹配: {lhs.bits} vs {rhs.bits}")
        bits = lhs.bits
        # 仅保留语法结构签名（不做代数化简，保证结构快速路径精确可对比）
        sig = (op, bits, lhs.signature, rhs.signature)
        return self._intern(op, bits, sig, operands=(lhs.id, rhs.id), origin=origin)

    def collect_origins(self, node: ExprNode) -> List[str]:
        seen = set()
        ordered: List[str] = []

        def dfs(nid: int) -> None:
            n = self.nodes[nid]
            for child in n.operands:
                dfs(child)
            if n.origin is not None:
                s = str(n.origin)
                if s not in seen:
                    seen.add(s)
                    ordered.append(s)

        dfs(node.id)
        return ordered

    def format_expr(self, node: ExprNode, max_depth: int = 6) -> str:
        if node.op == "sym":
            return str(node.value)
        if node.op == "const":
            # 有符号 32 位展示更友好
            v = int(node.value)
            if v >= (1 << (node.bits - 1)):
                v -= 1 << node.bits
            return str(v)
        if max_depth <= 0:
            return f"#{node.id}"
        sym_map = {"bv_add": "+", "bv_sub": "-", "bv_mul": "*"}
        l = self.format_expr(self.nodes[node.operands[0]], max_depth - 1)
        r = self.format_expr(self.nodes[node.operands[1]], max_depth - 1)
        return f"({l} {sym_map[node.op]} {r})"

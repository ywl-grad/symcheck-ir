"""符号计算图（ExprGraph）：维护位向量 DAG、结构哈希、源码行号溯源与反例 DAG 求值链。"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .errors import Origin


@dataclass(frozen=True)
class ExprNode:
    id: int
    op: str  # "sym", "const", "bv_add", "bv_sub", "bv_mul", "bv_and", "bv_or", "bv_xor", "bv_shl", "bv_ashr", "bv_lshr", "bv_smin", "bv_smax"
    bits: int
    value: Optional[object] = None  # sym name (str) or const int
    operands: Tuple[int, ...] = ()
    origin: Optional[Origin] = None
    # 结构签名：仅依赖输入槽位坐标与运算结构，不依赖临时变量或节点编号
    signature: Tuple = ()


def _to_signed(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    v = val & mask
    if v >= (1 << (bits - 1)):
        v -= 1 << bits
    return v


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
        sig = (op, bits, lhs.signature, rhs.signature)
        return self._intern(op, bits, sig, operands=(lhs.id, rhs.id), origin=origin)

    def count_subgraph_nodes(self, root: ExprNode) -> int:
        visited = set()
        stack = [root.id]
        while stack:
            nid = stack.pop()
            if nid in visited:
                continue
            visited.add(nid)
            for child in self.nodes[nid].operands:
                if child not in visited:
                    stack.append(child)
        return len(visited)

    def eval_counterexample_trace(
        self,
        root: ExprNode,
        slot_values: Dict[str, int],
        max_steps: int = 16,
    ) -> List[Dict]:
        """在反例输入赋值下自底向上求值，生成带行号的 DAG 中间计算链溯源。"""
        order: List[int] = []
        visited = set()

        def dfs(nid: int) -> None:
            if nid in visited:
                return
            visited.add(nid)
            for child in self.nodes[nid].operands:
                dfs(child)
            order.append(nid)

        dfs(root.id)
        vals: Dict[int, int] = {}
        trace: List[Dict] = []

        for nid in order:
            n = self.nodes[nid]
            mask = (1 << n.bits) - 1
            if n.op == "sym":
                raw = slot_values.get(str(n.value), 0) & mask
                vals[nid] = raw
            elif n.op == "const":
                vals[nid] = int(n.value) & mask
            else:
                lv = vals[n.operands[0]]
                rv = vals[n.operands[1]]
                sl = _to_signed(lv, n.bits)
                sr = _to_signed(rv, n.bits)
                if n.op == "bv_add":
                    res = (lv + rv) & mask
                elif n.op == "bv_sub":
                    res = (lv - rv) & mask
                elif n.op == "bv_mul":
                    res = (lv * rv) & mask
                elif n.op == "bv_and":
                    res = lv & rv
                elif n.op == "bv_or":
                    res = lv | rv
                elif n.op == "bv_xor":
                    res = lv ^ rv
                elif n.op == "bv_shl":
                    shift = rv & (n.bits - 1) if rv < n.bits else n.bits
                    res = (lv << shift) & mask if shift < n.bits else 0
                elif n.op == "bv_ashr":
                    shift = rv if rv < n.bits else n.bits - 1
                    res = (sl >> shift) & mask
                elif n.op == "bv_lshr":
                    res = (lv >> rv) & mask if rv < n.bits else 0
                elif n.op == "bv_smin":
                    res = (sl if sl <= sr else sr) & mask
                elif n.op == "bv_smax":
                    res = (sl if sl >= sr else sr) & mask
                else:
                    raise ValueError(f"未知操作: {n.op}")
                vals[nid] = res
                trace.append(
                    {
                        "node_id": nid,
                        "op": n.op,
                        "lhs": _to_signed(lv, n.bits),
                        "rhs": _to_signed(rv, n.bits),
                        "value": _to_signed(res, n.bits),
                        "origin": str(n.origin) if n.origin else None,
                    }
                )
        if len(trace) > max_steps:
            return trace[-max_steps:]
        return trace

    def format_expr(self, node: ExprNode, max_depth: int = 6) -> str:
        if node.op == "sym":
            return str(node.value)
        if node.op == "const":
            return str(_to_signed(int(node.value), node.bits))
        if max_depth <= 0:
            return f"#{node.id}"
        sym_map = {
            "bv_add": "+",
            "bv_sub": "-",
            "bv_mul": "*",
            "bv_and": "&",
            "bv_or": "|",
            "bv_xor": "^",
            "bv_shl": "<<",
            "bv_ashr": ">>a",
            "bv_lshr": ">>u",
        }
        l = self.format_expr(self.nodes[node.operands[0]], max_depth - 1)
        r = self.format_expr(self.nodes[node.operands[1]], max_depth - 1)
        if node.op in sym_map:
            return f"({l} {sym_map[node.op]} {r})"
        if node.op == "bv_smin":
            return f"min({l}, {r})"
        if node.op == "bv_smax":
            return f"max({l}, {r})"
        return f"{node.op}({l}, {r})"

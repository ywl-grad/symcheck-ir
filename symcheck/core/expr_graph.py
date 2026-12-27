"""符号计算图（ExprGraph）：维护位向量 DAG、结构哈希、AC 规范化签名、源码行号溯源与反例求值链。"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .errors import Origin


_AC_OPS = frozenset({"bv_add", "bv_mul", "bv_and", "bv_or", "bv_xor", "bv_smin", "bv_smax"})
_COMMUTATIVE_CMPS = frozenset({"cmp_eq", "cmp_ne"})


@dataclass(frozen=True)
class ExprNode:
    id: int
    op: str
    bits: int
    value: Optional[object] = None  # sym name (str) or const int
    operands: Tuple[int, ...] = ()
    origin: Optional[Origin] = None
    # 字面结构签名：仅依赖输入槽位坐标与运算树结构，不依赖临时变量或节点编号
    signature: Tuple = ()


def _to_signed(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    v = val & mask
    if v >= (1 << (bits - 1)):
        v -= 1 << bits
    return v


class ExprGraph:
    """按值哈希去重（Hash-Consing）的符号表达式 DAG，支持 AC 规范化快速等价签名。"""

    def __init__(self) -> None:
        self.nodes: List[ExprNode] = []
        self._dedup: Dict[Tuple, ExprNode] = {}
        self._canon_cache: Dict[int, Tuple] = {}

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

    def cmp(self, pred: str, lhs: ExprNode, rhs: ExprNode, origin: Optional[Origin] = None) -> ExprNode:
        if lhs.bits != rhs.bits:
            raise ValueError(f"比较操作位宽不匹配: {lhs.bits} vs {rhs.bits}")
        op = f"cmp_{pred}"
        sig = (op, 1, lhs.signature, rhs.signature)
        return self._intern(op, 1, sig, operands=(lhs.id, rhs.id), origin=origin)

    def ite(
        self,
        cond: ExprNode,
        true_val: ExprNode,
        false_val: ExprNode,
        origin: Optional[Origin] = None,
    ) -> ExprNode:
        if cond.bits != 1:
            raise ValueError(f"条件表达式必须为 1-bit 布尔类型，收到 {cond.bits}-bit")
        if true_val.bits != false_val.bits:
            raise ValueError(f"ITE 分支位宽不匹配: {true_val.bits} vs {false_val.bits}")
        if true_val.id == false_val.id:
            return true_val
        bits = true_val.bits
        sig = ("bv_ite", bits, cond.signature, true_val.signature, false_val.signature)
        return self._intern(
            "bv_ite",
            bits,
            sig,
            operands=(cond.id, true_val.id, false_val.id),
            origin=origin,
        )

    def canonical_signature(self, node: ExprNode) -> Tuple:
        """
        计算模 2^w 位向量语义保真（Sound）的 AC 规范化签名（O(K log K) 线性拍平）：
        - 对满足交换律与结合律的算子（bv_add/bv_mul/bv_and/bv_or/bv_xor/bv_smin/bv_smax）
          直接沿同算子子树一次性收集叶项，跳过中间同算子节点的重复排序，避免左结合链 O(K^2) 退化；
        - 执行常量折叠、单位元消除（+0, *1, |0, ^0, &all1）、吸收元规约（*0, &0, |all1）及规范排序；
        - 对非交换算子（bv_sub, 移位, 有序比较, bv_ite）保持操作数顺序。
        """
        if node.id in self._canon_cache:
            return self._canon_cache[node.id]

        # 显式栈后序计算：对于 AC 算子直接收集其边界子项，不对中间同算子节点反复建大 tuple
        stack: List[Tuple[int, bool]] = [(node.id, False)]
        in_progress = set()

        while stack:
            nid, expanded = stack.pop()
            if nid in self._canon_cache:
                continue
            n = self.nodes[nid]
            if expanded:
                self._canon_cache[nid] = self._compute_canonical(n)
                continue
            if nid in in_progress:
                continue
            in_progress.add(nid)
            stack.append((nid, True))
            if n.op in _AC_OPS:
                # 仅将非同算子边界子项压栈，跳过中间同算子链
                ac_stack = list(n.operands)
                while ac_stack:
                    cid = ac_stack.pop()
                    cn = self.nodes[cid]
                    if cn.op == n.op and cn.bits == n.bits and cid not in self._canon_cache:
                        ac_stack.extend(cn.operands)
                    elif cid not in self._canon_cache and cid not in in_progress:
                        stack.append((cid, False))
            else:
                for cid in n.operands:
                    if cid not in self._canon_cache and cid not in in_progress:
                        stack.append((cid, False))

        return self._canon_cache[node.id]

    def _collect_ac_boundary_sigs(self, n: ExprNode) -> List[Tuple]:
        terms: List[Tuple] = []
        ac_stack = list(n.operands)
        while ac_stack:
            cid = ac_stack.pop()
            cn = self.nodes[cid]
            if cn.op == n.op and cn.bits == n.bits:
                if cid in self._canon_cache:
                    cs = self._canon_cache[cid]
                    if cs[0] == n.op and cs[1] == n.bits:
                        terms.extend(cs[2])
                    else:
                        terms.append(cs)
                else:
                    ac_stack.extend(cn.operands)
            else:
                cs = self._canon_cache[cid]
                if cs[0] == n.op and cs[1] == n.bits:
                    terms.extend(cs[2])
                else:
                    terms.append(cs)
        return terms

    def _compute_canonical(self, n: ExprNode) -> Tuple:
        if n.op == "sym":
            return ("sym", n.bits, str(n.value))
        if n.op == "const":
            return ("const", n.bits, int(n.value))

        mask = (1 << n.bits) - 1

        if n.op in _AC_OPS:
            terms = self._collect_ac_boundary_sigs(n)

            consts: List[int] = []
            non_consts: List[Tuple] = []
            for t in terms:
                if t[0] == "const":
                    consts.append(int(t[2]))
                else:
                    non_consts.append(t)

            if n.op == "bv_add":
                acc = sum(consts) & mask if consts else 0
                if not non_consts:
                    return ("const", n.bits, acc)
                if acc != 0:
                    non_consts.append(("const", n.bits, acc))
            elif n.op == "bv_mul":
                acc = 1
                for c in consts:
                    acc = (acc * c) & mask
                if acc == 0:
                    return ("const", n.bits, 0)
                if not non_consts:
                    return ("const", n.bits, acc)
                if acc != 1:
                    non_consts.append(("const", n.bits, acc))
            elif n.op == "bv_and":
                acc = mask
                for c in consts:
                    acc &= c
                if acc == 0:
                    return ("const", n.bits, 0)
                if not non_consts:
                    return ("const", n.bits, acc)
                if acc != mask:
                    non_consts.append(("const", n.bits, acc))
            elif n.op == "bv_or":
                acc = 0
                for c in consts:
                    acc |= c
                if acc == mask:
                    return ("const", n.bits, mask)
                if not non_consts:
                    return ("const", n.bits, acc)
                if acc != 0:
                    non_consts.append(("const", n.bits, acc))
            elif n.op == "bv_xor":
                acc = 0
                for c in consts:
                    acc ^= c
                if not non_consts:
                    return ("const", n.bits, acc)
                if acc != 0:
                    non_consts.append(("const", n.bits, acc))
            elif n.op in ("bv_smin", "bv_smax"):
                if consts:
                    signed_cs = [_to_signed(c, n.bits) for c in consts]
                    chosen = min(signed_cs) if n.op == "bv_smin" else max(signed_cs)
                    c_term = ("const", n.bits, chosen & mask)
                    if not non_consts:
                        return c_term
                    non_consts.append(c_term)
                # 极值满足幂等律：min(x, x) = x
                non_consts = list(dict.fromkeys(non_consts))

            if len(non_consts) == 1:
                return non_consts[0]
            non_consts.sort(key=repr)
            return (n.op, n.bits, tuple(non_consts))

        child_sigs = [self._canon_cache[cid] for cid in n.operands]

        if n.op in _COMMUTATIVE_CMPS:
            a, b = child_sigs
            if repr(a) > repr(b):
                a, b = b, a
            return (n.op, n.bits, a, b)

        if n.op == "bv_ite":
            c_sig, t_sig, f_sig = child_sigs
            if t_sig == f_sig:
                return t_sig
            return ("bv_ite", n.bits, c_sig, t_sig, f_sig)

        return (n.op, n.bits, *child_sigs)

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
        stack: List[Tuple[int, bool]] = [(root.id, False)]
        while stack:
            nid, expanded = stack.pop()
            if expanded:
                order.append(nid)
            elif nid not in visited:
                visited.add(nid)
                stack.append((nid, True))
                for child in self.nodes[nid].operands:
                    if child not in visited:
                        stack.append((child, False))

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
            elif n.op == "bv_ite":
                cv = vals[n.operands[0]]
                tv = vals[n.operands[1]]
                fv = vals[n.operands[2]]
                res = tv if cv != 0 else fv
                vals[nid] = res
                trace.append(
                    {
                        "node_id": nid,
                        "op": "bv_ite",
                        "lhs": bool(cv),
                        "rhs": f"{_to_signed(tv, n.bits)} : {_to_signed(fv, n.bits)}",
                        "value": _to_signed(res, n.bits),
                        "origin": str(n.origin) if n.origin else None,
                    }
                )
            elif n.op.startswith("cmp_"):
                pred = n.op[4:]
                l_node = self.nodes[n.operands[0]]
                lv = vals[n.operands[0]]
                rv = vals[n.operands[1]]
                sl = _to_signed(lv, l_node.bits)
                sr = _to_signed(rv, l_node.bits)
                if pred == "eq":
                    bres = lv == rv
                elif pred == "ne":
                    bres = lv != rv
                elif pred == "slt":
                    bres = sl < sr
                elif pred == "sle":
                    bres = sl <= sr
                elif pred == "sgt":
                    bres = sl > sr
                elif pred == "sge":
                    bres = sl >= sr
                elif pred == "ult":
                    bres = lv < rv
                elif pred == "ule":
                    bres = lv <= rv
                elif pred == "ugt":
                    bres = lv > rv
                elif pred == "uge":
                    bres = lv >= rv
                else:
                    raise ValueError(f"未知比较谓词: {pred}")
                vals[nid] = 1 if bres else 0
                trace.append(
                    {
                        "node_id": nid,
                        "op": n.op,
                        "lhs": sl,
                        "rhs": sr,
                        "value": int(bres),
                        "origin": str(n.origin) if n.origin else None,
                    }
                )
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
        if node.op == "bv_ite":
            c = self.format_expr(self.nodes[node.operands[0]], max_depth - 1)
            t = self.format_expr(self.nodes[node.operands[1]], max_depth - 1)
            f = self.format_expr(self.nodes[node.operands[2]], max_depth - 1)
            return f"({c} ? {t} : {f})"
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
            "cmp_eq": "==",
            "cmp_ne": "!=",
            "cmp_slt": "<",
            "cmp_sle": "<=",
            "cmp_sgt": ">",
            "cmp_sge": ">=",
            "cmp_ult": "<u",
            "cmp_ule": "<=u",
            "cmp_ugt": ">u",
            "cmp_uge": ">=u",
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

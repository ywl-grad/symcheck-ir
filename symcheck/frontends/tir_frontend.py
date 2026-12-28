"""TIR 前端：通过 Python AST 解析类 TileLang/TVM TIR 核函数（支持 int32/float32、条件分支、比较与选择）。"""

from __future__ import annotations
import ast
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from symcheck.core.errors import Origin, UnsupportedConstructError
from symcheck.core.expr_graph import f32_to_bits
from symcheck.core.ir import (
    BinOp,
    BufferDecl,
    CmpOp,
    ConstOp,
    DeallocOp,
    ForOp,
    IdxBinOp,
    IdxCmp,
    IdxCond,
    IdxConst,
    IdxLogicOp,
    IdxVar,
    IfOp,
    IndexExpr,
    LoadOp,
    Program,
    ProtocolOp,
    SelectOp,
    Stmt,
    StoreOp,
)


_INT_CMP_PRED_MAP = {
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "slt",
    ast.LtE: "sle",
    ast.Gt: "sgt",
    ast.GtE: "sge",
}

_FP_CMP_PRED_MAP = {
    ast.Eq: "oeq",
    ast.NotEq: "one",
    ast.Lt: "olt",
    ast.LtE: "ole",
    ast.Gt: "ogt",
    ast.GtE: "oge",
}


class _TirLowering:
    def __init__(self, filename: str) -> None:
        self.filename = filename
        self._counter = 0
        self.buf_dtypes: Dict[str, str] = {}
        self.tmp_dtypes: Dict[str, str] = {}

    def temp(self, dtype: str = "i32") -> str:
        name = f"%t{self._counter}"
        self._counter += 1
        self.tmp_dtypes[name] = dtype
        return name

    def origin(self, node: ast.AST) -> Origin:
        return Origin(self.filename, getattr(node, "lineno", 1))

    def parse_index(self, node: ast.AST, idx_vars: Set[str]) -> IndexExpr:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return IdxConst(node.value)
        if isinstance(node, ast.Name):
            if node.id in idx_vars:
                return IdxVar(node.id)
            raise UnsupportedConstructError(f"未知的索引变量: {node.id}", self.origin(node))
        if isinstance(node, ast.BinOp):
            lhs = self.parse_index(node.left, idx_vars)
            rhs = self.parse_index(node.right, idx_vars)
            if isinstance(node.op, ast.Add):
                return IdxBinOp("add", lhs, rhs)
            if isinstance(node.op, ast.Sub):
                return IdxBinOp("sub", lhs, rhs)
            if isinstance(node.op, ast.Mult):
                return IdxBinOp("mul", lhs, rhs)
        raise UnsupportedConstructError(f"不支持的索引表达式: {ast.dump(node)}", self.origin(node))

    def try_parse_idx_cond(self, node: ast.AST, idx_vars: Set[str]) -> Optional[IdxCond]:
        """尝试将条件表达式解析为纯静态索引条件（含 and/or 组合）；若涉及张量数据则返回 None。"""
        if isinstance(node, ast.BoolOp):
            op_name = "and" if isinstance(node.op, ast.And) else ("or" if isinstance(node.op, ast.Or) else None)
            if op_name is None or len(node.values) < 2:
                return None
            acc = self.try_parse_idx_cond(node.values[0], idx_vars)
            if acc is None:
                return None
            for v in node.values[1:]:
                nxt = self.try_parse_idx_cond(v, idx_vars)
                if nxt is None:
                    return None
                acc = IdxLogicOp(op_name, acc, nxt)
            return acc
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            pred = _INT_CMP_PRED_MAP.get(type(node.ops[0]))
            if pred is None:
                return None
            try:
                lhs = self.parse_index(node.left, idx_vars)
                rhs = self.parse_index(node.comparators[0], idx_vars)
                return IdxCmp(pred, lhs, rhs)
            except UnsupportedConstructError:
                return None
        return None

    def parse_subscript_indices(self, sub: ast.Subscript, idx_vars: Set[str]) -> Tuple[str, IndexExpr, IndexExpr]:
        if not isinstance(sub.value, ast.Name):
            raise UnsupportedConstructError("仅支持简单缓冲区名下标访问", self.origin(sub))
        sl = sub.slice
        if not isinstance(sl, ast.Tuple) or len(sl.elts) != 2:
            raise UnsupportedConstructError("仅支持二维缓冲区下标 [i, j]", self.origin(sub))
        return sub.value.id, self.parse_index(sl.elts[0], idx_vars), self.parse_index(sl.elts[1], idx_vars)

    def lower_cond_expr(
        self,
        expr: ast.AST,
        out: List[Stmt],
        idx_vars: Set[str],
        scalar_env: Dict[str, str],
    ) -> str:
        orig = self.origin(expr)
        if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
            lhs = self.lower_expr(expr.left, out, idx_vars, scalar_env)
            l_dtype = self.tmp_dtypes.get(lhs, "i32")
            rhs = self.lower_expr(expr.comparators[0], out, idx_vars, scalar_env, expected_dtype=l_dtype)
            r_dtype = self.tmp_dtypes.get(rhs, "i32")
            is_fp = l_dtype == "f32" or r_dtype == "f32"
            pred_map = _FP_CMP_PRED_MAP if is_fp else _INT_CMP_PRED_MAP
            pred = pred_map.get(type(expr.ops[0]))
            if pred is None:
                raise UnsupportedConstructError(f"不支持的比较运算符: {type(expr.ops[0]).__name__}", orig)
            t = self.temp("i1")
            out.append(CmpOp(t, pred, lhs, rhs, orig, is_float=is_fp))
            return t
        if isinstance(expr, ast.Name) and expr.id in scalar_env:
            return scalar_env[expr.id]
        raise UnsupportedConstructError(f"不支持的数据条件表达式: {ast.dump(expr)}", orig)

    def lower_expr(
        self,
        expr: ast.AST,
        out: List[Stmt],
        idx_vars: Set[str],
        scalar_env: Dict[str, str],
        expected_dtype: Optional[str] = None,
    ) -> str:
        orig = self.origin(expr)
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, float):
                t = self.temp("f32")
                out.append(ConstOp(t, f32_to_bits(expr.value), 32, orig, dtype="f32"))
                return t
            if isinstance(expr.value, int) and not isinstance(expr.value, bool):
                if expected_dtype == "f32":
                    t = self.temp("f32")
                    out.append(ConstOp(t, f32_to_bits(float(expr.value)), 32, orig, dtype="f32"))
                    return t
                t = self.temp("i32")
                out.append(ConstOp(t, int(expr.value), 32, orig, dtype="i32"))
                return t
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            if isinstance(expr.operand, ast.Constant):
                if isinstance(expr.operand.value, float):
                    t = self.temp("f32")
                    out.append(ConstOp(t, f32_to_bits(-float(expr.operand.value)), 32, orig, dtype="f32"))
                    return t
                if isinstance(expr.operand.value, int) and not isinstance(expr.operand.value, bool):
                    if expected_dtype == "f32":
                        t = self.temp("f32")
                        out.append(ConstOp(t, f32_to_bits(-float(expr.operand.value)), 32, orig, dtype="f32"))
                        return t
                    t = self.temp("i32")
                    out.append(ConstOp(t, -int(expr.operand.value), 32, orig, dtype="i32"))
                    return t
        if isinstance(expr, ast.Name):
            if expr.id in scalar_env:
                return scalar_env[expr.id]
            raise UnsupportedConstructError(f"未定义的标量变量: {expr.id}", orig)
        if isinstance(expr, ast.Subscript):
            buf, r, c = self.parse_subscript_indices(expr, idx_vars)
            dtype = self.buf_dtypes.get(buf, "i32")
            t = self.temp(dtype)
            out.append(LoadOp(t, buf, r, c, orig))
            return t
        if isinstance(expr, ast.IfExp):
            cond_tmp = self.lower_cond_expr(expr.test, out, idx_vars, scalar_env)
            t_val = self.lower_expr(expr.body, out, idx_vars, scalar_env, expected_dtype=expected_dtype)
            branch_dtype = self.tmp_dtypes.get(t_val, expected_dtype or "i32")
            f_val = self.lower_expr(expr.orelse, out, idx_vars, scalar_env, expected_dtype=branch_dtype)
            t = self.temp(branch_dtype)
            out.append(SelectOp(t, cond_tmp, t_val, f_val, orig))
            return t
        if isinstance(expr, ast.Compare):
            return self.lower_cond_expr(expr, out, idx_vars, scalar_env)
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in ("min", "max", "lshr") and len(expr.args) == 2:
                lhs = self.lower_expr(expr.args[0], out, idx_vars, scalar_env)
                rhs = self.lower_expr(expr.args[1], out, idx_vars, scalar_env)
                op_map = {"min": "bv_smin", "max": "bv_smax", "lshr": "bv_lshr"}
                t = self.temp("i32")
                out.append(BinOp(t, op_map[expr.func.attr], lhs, rhs, orig))
                return t
            if isinstance(expr.func, ast.Attribute) and expr.func.attr == "select" and len(expr.args) == 3:
                cond_tmp = self.lower_cond_expr(expr.args[0], out, idx_vars, scalar_env)
                t_val = self.lower_expr(expr.args[1], out, idx_vars, scalar_env, expected_dtype=expected_dtype)
                branch_dtype = self.tmp_dtypes.get(t_val, expected_dtype or "i32")
                f_val = self.lower_expr(expr.args[2], out, idx_vars, scalar_env, expected_dtype=branch_dtype)
                t = self.temp(branch_dtype)
                out.append(SelectOp(t, cond_tmp, t_val, f_val, orig))
                return t
            raise UnsupportedConstructError(f"不支持的表达式调用: {ast.dump(expr)}", orig)
        if isinstance(expr, ast.BinOp):
            lhs = self.lower_expr(expr.left, out, idx_vars, scalar_env, expected_dtype=expected_dtype)
            l_dtype = self.tmp_dtypes.get(lhs, "i32")
            rhs = self.lower_expr(expr.right, out, idx_vars, scalar_env, expected_dtype=l_dtype)
            r_dtype = self.tmp_dtypes.get(rhs, "i32")
            if l_dtype == "f32" or r_dtype == "f32":
                fp_table = {
                    ast.Add: "fp_add",
                    ast.Sub: "fp_sub",
                    ast.Mult: "fp_mul",
                }
                op = fp_table.get(type(expr.op))
                if op is None:
                    raise UnsupportedConstructError(f"不支持的浮点运算符: {type(expr.op).__name__}", orig)
                t = self.temp("f32")
                out.append(BinOp(t, op, lhs, rhs, orig))
                return t
            op_table = {
                ast.Add: "bv_add",
                ast.Sub: "bv_sub",
                ast.Mult: "bv_mul",
                ast.BitAnd: "bv_and",
                ast.BitOr: "bv_or",
                ast.BitXor: "bv_xor",
                ast.LShift: "bv_shl",
                ast.RShift: "bv_ashr",
            }
            op = op_table.get(type(expr.op))
            if op is None:
                raise UnsupportedConstructError(f"不支持的算术运算符: {type(expr.op).__name__}", orig)
            t = self.temp("i32")
            out.append(BinOp(t, op, lhs, rhs, orig))
            return t
        raise UnsupportedConstructError(f"不支持的表达式节点: {type(expr).__name__}", orig)

    def lower_stmts(
        self,
        stmts: List[ast.stmt],
        buffers: List[BufferDecl],
        idx_vars: Set[str],
        scalar_env: Dict[str, str],
    ) -> List[Stmt]:
        out: List[Stmt] = []
        for s in stmts:
            orig = self.origin(s)
            if isinstance(s, ast.Assign):
                if len(s.targets) != 1:
                    raise UnsupportedConstructError("不支持多重赋值", orig)
                target = s.targets[0]
                if isinstance(target, ast.Name):
                    if isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "alloc_buffer":
                        shape, bits, dtype = self._parse_buffer_spec(s.value, orig)
                        buffers.append(BufferDecl(target.id, shape, bits, dtype=dtype, is_local=True))
                        self.buf_dtypes[target.id] = dtype
                        continue
                    val_tmp = self.lower_expr(s.value, out, idx_vars, scalar_env)
                    scalar_env[target.id] = val_tmp
                    continue
                if isinstance(target, ast.Subscript):
                    buf, r, c = self.parse_subscript_indices(target, idx_vars)
                    exp_dt = self.buf_dtypes.get(buf, "i32")
                    val_tmp = self.lower_expr(s.value, out, idx_vars, scalar_env, expected_dtype=exp_dt)
                    out.append(StoreOp(buf, r, c, val_tmp, orig))
                    continue
                raise UnsupportedConstructError(f"不支持的赋值目标: {type(target).__name__}", orig)
            elif isinstance(s, ast.If):
                idx_cond = self.try_parse_idx_cond(s.test, idx_vars)
                if idx_cond is not None:
                    then_body = tuple(self.lower_stmts(s.body, buffers, set(idx_vars), dict(scalar_env)))
                    else_body = tuple(self.lower_stmts(s.orelse, buffers, set(idx_vars), dict(scalar_env)))
                    out.append(IfOp(idx_cond, None, then_body, else_body, orig))
                else:
                    cond_tmp = self.lower_cond_expr(s.test, out, idx_vars, scalar_env)
                    then_body = tuple(self.lower_stmts(s.body, buffers, set(idx_vars), dict(scalar_env)))
                    else_body = tuple(self.lower_stmts(s.orelse, buffers, set(idx_vars), dict(scalar_env)))
                    out.append(IfOp(None, cond_tmp, then_body, else_body, orig))
            elif isinstance(s, ast.For):
                if not isinstance(s.target, ast.Name):
                    raise UnsupportedConstructError("循环变量必须为单个标识符", orig)
                if not (isinstance(s.iter, ast.Call) and isinstance(s.iter.func, ast.Name) and s.iter.func.id == "range"):
                    raise UnsupportedConstructError("仅支持 range(...) 静态循环", orig)
                args = s.iter.args
                if len(args) == 1:
                    start, stop, step = IdxConst(0), self.parse_index(args[0], idx_vars), IdxConst(1)
                elif len(args) == 2:
                    start, stop, step = self.parse_index(args[0], idx_vars), self.parse_index(args[1], idx_vars), IdxConst(1)
                elif len(args) == 3:
                    start, stop, step = (
                        self.parse_index(args[0], idx_vars),
                        self.parse_index(args[1], idx_vars),
                        self.parse_index(args[2], idx_vars),
                    )
                else:
                    raise UnsupportedConstructError("range 参数数量非法", orig)
                child_idx = set(idx_vars)
                child_idx.add(s.target.id)
                body = tuple(self.lower_stmts(s.body, buffers, child_idx, dict(scalar_env)))
                out.append(ForOp(s.target.id, start, stop, step, body, orig))
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
                func = s.value.func
                if isinstance(func, ast.Attribute) and func.attr in ("accel_config", "accel_compute", "accel_release"):
                    action = func.attr.replace("accel_", "")
                    out.append(ProtocolOp(action, orig))
                elif isinstance(func, ast.Attribute) and func.attr == "dealloc_buffer" and len(s.value.args) == 1:
                    arg = s.value.args[0]
                    if not isinstance(arg, ast.Name):
                        raise UnsupportedConstructError("dealloc_buffer 参数必须为缓冲区标识符", orig)
                    out.append(DeallocOp(arg.id, orig))
                else:
                    raise UnsupportedConstructError(f"不支持的调用语句: {ast.dump(s.value)}", orig)
            elif isinstance(s, ast.While):
                raise UnsupportedConstructError("不支持动态 while 循环", orig)
            elif isinstance(s, ast.Pass):
                continue
            else:
                raise UnsupportedConstructError(f"不支持的 TIR 语句: {type(s).__name__}", orig)
        return out

    def _parse_buffer_spec(self, call: ast.Call, orig: Origin) -> Tuple[Tuple[int, int], int, str]:
        if len(call.args) < 2:
            raise UnsupportedConstructError("T.Buffer 需要 shape 和 dtype 两个参数", orig)
        shape_node, dtype_node = call.args[0], call.args[1]
        if not isinstance(shape_node, ast.Tuple) or len(shape_node.elts) != 2:
            raise UnsupportedConstructError("仅支持二维静态形状缓冲区", orig)
        dims = []
        for elt in shape_node.elts:
            if not (isinstance(elt, ast.Constant) and isinstance(elt.value, int)):
                raise UnsupportedConstructError("不支持动态维度缓冲区", orig)
            dims.append(int(elt.value))
        if not (isinstance(dtype_node, ast.Constant) and isinstance(dtype_node.value, str)):
            raise UnsupportedConstructError("dtype 必须为字符串常量", orig)
        dtype = dtype_node.value
        if dtype == "int32":
            return (dims[0], dims[1]), 32, "i32"
        if dtype == "float32":
            return (dims[0], dims[1]), 32, "f32"
        raise UnsupportedConstructError(f"未建模的数据类型: {dtype}（当前仅支持 int32 / float32）", orig)


def parse_tir(path: Path) -> Program:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1:
        raise UnsupportedConstructError("TIR 文件必须包含且仅包含一个核函数", Origin(path.name, 1))
    fn = funcs[0]
    lower = _TirLowering(path.name)
    buffers: List[BufferDecl] = []
    for arg in fn.args.args:
        orig = lower.origin(arg)
        ann = arg.annotation
        if not (isinstance(ann, ast.Call) and isinstance(ann.func, ast.Attribute) and ann.func.attr == "Buffer"):
            raise UnsupportedConstructError(f"参数 {arg.arg} 缺少 T.Buffer 注解", orig)
        shape, bits, dtype = lower._parse_buffer_spec(ann, orig)
        buffers.append(BufferDecl(arg.arg, shape, bits, dtype=dtype, is_local=False))
        lower.buf_dtypes[arg.arg] = dtype
    body = lower.lower_stmts(fn.body, buffers, set(), {})
    return Program(name=fn.name, source_file=path.name, buffers=buffers, body=body)

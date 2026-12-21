"""TIR 前端：通过 Python AST 解析类 TileLang/TVM TIR 核函数并转换为统一 IR。"""

from __future__ import annotations
import ast
from pathlib import Path
from typing import List, Tuple

from symcheck.core.errors import Origin, UnsupportedConstructError
from symcheck.core.ir import (
    BinOp,
    BufferDecl,
    ConstOp,
    DeallocOp,
    ForOp,
    IdxBinOp,
    IdxConst,
    IdxVar,
    IndexExpr,
    LoadOp,
    Program,
    ProtocolOp,
    Stmt,
    StoreOp,
)


class _TirLowering:
    def __init__(self, filename: str) -> None:
        self.filename = filename
        self._counter = 0

    def temp(self) -> str:
        name = f"%t{self._counter}"
        self._counter += 1
        return name

    def origin(self, node: ast.AST) -> Origin:
        return Origin(self.filename, getattr(node, "lineno", 1))

    def parse_index(self, node: ast.AST) -> IndexExpr:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return IdxConst(node.value)
        if isinstance(node, ast.Name):
            return IdxVar(node.id)
        if isinstance(node, ast.BinOp):
            lhs = self.parse_index(node.left)
            rhs = self.parse_index(node.right)
            if isinstance(node.op, ast.Add):
                return IdxBinOp("add", lhs, rhs)
            if isinstance(node.op, ast.Sub):
                return IdxBinOp("sub", lhs, rhs)
            if isinstance(node.op, ast.Mult):
                return IdxBinOp("mul", lhs, rhs)
        raise UnsupportedConstructError(f"不支持的索引表达式: {ast.dump(node)}", self.origin(node))

    def parse_subscript_indices(self, sub: ast.Subscript) -> Tuple[str, IndexExpr, IndexExpr]:
        if not isinstance(sub.value, ast.Name):
            raise UnsupportedConstructError("仅支持简单缓冲区名下标访问", self.origin(sub))
        sl = sub.slice
        if not isinstance(sl, ast.Tuple) or len(sl.elts) != 2:
            raise UnsupportedConstructError("仅支持二维缓冲区下标 [i, j]", self.origin(sub))
        return sub.value.id, self.parse_index(sl.elts[0]), self.parse_index(sl.elts[1])

    def lower_expr(self, expr: ast.AST, out: List[Stmt]) -> str:
        orig = self.origin(expr)
        if isinstance(expr, ast.Constant) and isinstance(expr.value, int):
            t = self.temp()
            out.append(ConstOp(t, int(expr.value), 32, orig))
            return t
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            if isinstance(expr.operand, ast.Constant) and isinstance(expr.operand.value, int):
                t = self.temp()
                out.append(ConstOp(t, -int(expr.operand.value), 32, orig))
                return t
        if isinstance(expr, ast.Subscript):
            buf, r, c = self.parse_subscript_indices(expr)
            t = self.temp()
            out.append(LoadOp(t, buf, r, c, orig))
            return t
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in ("min", "max", "lshr") and len(expr.args) == 2:
                lhs = self.lower_expr(expr.args[0], out)
                rhs = self.lower_expr(expr.args[1], out)
                op_map = {"min": "bv_smin", "max": "bv_smax", "lshr": "bv_lshr"}
                t = self.temp()
                out.append(BinOp(t, op_map[expr.func.attr], lhs, rhs, orig))
                return t
            raise UnsupportedConstructError(f"不支持的表达式调用: {ast.dump(expr)}", orig)
        if isinstance(expr, ast.BinOp):
            lhs = self.lower_expr(expr.left, out)
            rhs = self.lower_expr(expr.right, out)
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
            t = self.temp()
            out.append(BinOp(t, op, lhs, rhs, orig))
            return t
        raise UnsupportedConstructError(f"不支持的表达式节点: {type(expr).__name__}", orig)

    def lower_stmts(self, stmts: List[ast.stmt], buffers: List[BufferDecl]) -> List[Stmt]:
        out: List[Stmt] = []
        for s in stmts:
            orig = self.origin(s)
            if isinstance(s, ast.Assign):
                if len(s.targets) != 1:
                    raise UnsupportedConstructError("不支持多重赋值", orig)
                target = s.targets[0]
                if isinstance(target, ast.Name) and isinstance(s.value, ast.Call):
                    if isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "alloc_buffer":
                        shape, bits = self._parse_buffer_spec(s.value, orig)
                        buffers.append(BufferDecl(target.id, shape, bits, is_local=True))
                        continue
                    raise UnsupportedConstructError("不支持的函数调用赋值", orig)
                if isinstance(target, ast.Subscript):
                    buf, r, c = self.parse_subscript_indices(target)
                    val_tmp = self.lower_expr(s.value, out)
                    out.append(StoreOp(buf, r, c, val_tmp, orig))
                    continue
                raise UnsupportedConstructError(f"不支持的赋值目标: {type(target).__name__}", orig)
            elif isinstance(s, ast.For):
                if not isinstance(s.target, ast.Name):
                    raise UnsupportedConstructError("循环变量必须为单个标识符", orig)
                if not (isinstance(s.iter, ast.Call) and isinstance(s.iter.func, ast.Name) and s.iter.func.id == "range"):
                    raise UnsupportedConstructError("仅支持 range(...) 静态循环", orig)
                args = s.iter.args
                if len(args) == 1:
                    start, stop, step = IdxConst(0), self.parse_index(args[0]), IdxConst(1)
                elif len(args) == 2:
                    start, stop, step = self.parse_index(args[0]), self.parse_index(args[1]), IdxConst(1)
                elif len(args) == 3:
                    start, stop, step = self.parse_index(args[0]), self.parse_index(args[1]), self.parse_index(args[2])
                else:
                    raise UnsupportedConstructError("range 参数数量非法", orig)
                body = tuple(self.lower_stmts(s.body, buffers))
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

    def _parse_buffer_spec(self, call: ast.Call, orig: Origin) -> Tuple[Tuple[int, int], int]:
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
        if dtype != "int32":
            raise UnsupportedConstructError(f"未建模的数据类型: {dtype}（当前仅支持 int32）", orig)
        return (dims[0], dims[1]), 32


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
        shape, bits = lower._parse_buffer_spec(ann, orig)
        buffers.append(BufferDecl(arg.arg, shape, bits, is_local=False))
    body = lower.lower_stmts(fn.body, buffers)
    return Program(name=fn.name, source_file=path.name, buffers=buffers, body=body)

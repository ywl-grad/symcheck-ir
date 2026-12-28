"""MLIR 前端：使用 xDSL 解析标准 MLIR（含 i32/f32、cmpi/cmpf/select/scf.if）及协议原语，并提取源码行号。"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from xdsl.context import Context
from xdsl.dialects import arith, builtin, func, memref, scf
from xdsl.dialects.builtin import Float32Type, FloatAttr, IndexType, IntegerAttr, IntegerType, MemRefType
from xdsl.parser import Parser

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


def _build_context() -> Context:
    ctx = Context(allow_unregistered=True)
    ctx.load_dialect(builtin.Builtin)
    ctx.load_dialect(func.Func)
    ctx.load_dialect(arith.Arith)
    ctx.load_dialect(scf.Scf)
    ctx.load_dialect(memref.MemRef)
    return ctx


class _LineTracker:
    """按顺序将 MLIR 操作匹配回原始文本行号，用于精确错误定位。"""

    def __init__(self, filename: str, lines: List[str]) -> None:
        self.filename = filename
        self.lines = lines
        self.cursor = 0

    def locate(self, token: str) -> Origin:
        for idx in range(self.cursor, len(self.lines)):
            if token in self.lines[idx]:
                self.cursor = idx + 1
                return Origin(self.filename, idx + 1)
        for idx, line in enumerate(self.lines):
            if token in line:
                return Origin(self.filename, idx + 1)
        return Origin(self.filename, max(1, self.cursor))


_ARITH_BV_MAP = {
    "arith.addi": "bv_add",
    "arith.subi": "bv_sub",
    "arith.muli": "bv_mul",
    "arith.andi": "bv_and",
    "arith.ori": "bv_or",
    "arith.xori": "bv_xor",
    "arith.shli": "bv_shl",
    "arith.shrsi": "bv_ashr",
    "arith.shrui": "bv_lshr",
    "arith.minsi": "bv_smin",
    "arith.maxsi": "bv_smax",
}

_ARITH_FP_MAP = {
    "arith.addf": "fp_add",
    "arith.subf": "fp_sub",
    "arith.mulf": "fp_mul",
}

_CMPI_PRED_ENUM = {
    0: "eq",
    1: "ne",
    2: "slt",
    3: "sle",
    4: "sgt",
    5: "sge",
    6: "ult",
    7: "ule",
    8: "ugt",
    9: "uge",
}

_CMPF_PRED_ENUM = {
    1: "oeq",
    2: "ogt",
    3: "oge",
    4: "olt",
    5: "ole",
    6: "one",
}


def _extract_pred(op, enum_map: Dict[int, str], label: str, orig: Origin) -> str:
    pred_attr = getattr(op, "predicate", None)
    if pred_attr is None:
        pred_attr = op.properties.get("predicate")
    if pred_attr is None:
        pred_attr = op.attributes.get("predicate")
    if isinstance(pred_attr, IntegerAttr):
        code = int(pred_attr.value.data)
        if code in enum_map:
            return enum_map[code]
    if hasattr(pred_attr, "data") and str(pred_attr.data) in enum_map.values():
        return str(pred_attr.data)
    raise UnsupportedConstructError(f"不支持的 {label} 谓词: {pred_attr}", orig)


def _is_supported_scalar_type(typ) -> bool:
    return (isinstance(typ, IntegerType) and typ.width.data == 32) or isinstance(typ, Float32Type)


class _MlirLowering:
    def __init__(self, filename: str, lines: List[str]) -> None:
        self.filename = filename
        self.tracker = _LineTracker(filename, lines)
        self._counter = 0
        self.buffers: List[BufferDecl] = []
        self.buf_names: Dict[object, str] = {}

    def temp(self) -> str:
        name = f"%m{self._counter}"
        self._counter += 1
        return name

    def _parse_memref_type(self, typ, orig: Origin) -> Tuple[Tuple[int, int], int, str]:
        if not isinstance(typ, MemRefType):
            raise UnsupportedConstructError(f"不支持的参数类型: {typ}", orig)
        shape = tuple(typ.get_shape())
        if len(shape) != 2:
            raise UnsupportedConstructError(f"仅支持二维 memref，收到 {len(shape)} 维", orig)
        if any(d < 0 for d in shape):
            raise UnsupportedConstructError(f"不支持动态维度 memref: {typ}", orig)
        elem = typ.element_type
        if isinstance(elem, IntegerType) and elem.width.data == 32:
            return (int(shape[0]), int(shape[1])), 32, "i32"
        if isinstance(elem, Float32Type):
            return (int(shape[0]), int(shape[1])), 32, "f32"
        raise UnsupportedConstructError(f"未建模的元素类型: {elem}（当前仅支持 i32 / f32）", orig)

    def lower_block(
        self,
        block,
        idx_map: Dict[object, IndexExpr],
        val_map: Dict[object, str],
        idx_cond_map: Optional[Dict[object, IdxCond]] = None,
    ) -> Tuple[List[Stmt], Optional[str]]:
        if idx_cond_map is None:
            idx_cond_map = {}
        out: List[Stmt] = []
        yield_val: Optional[str] = None
        for op in block.ops:
            if op.name == "builtin.unregistered":
                op_name_attr = getattr(op, "op_name", None) or op.properties.get("op_name") or op.attributes.get("op_name")
                name = op_name_attr.data if op_name_attr is not None and hasattr(op_name_attr, "data") else op.name
            else:
                name = op.name
            if name == "func.return":
                continue
            if name == "scf.yield":
                if len(op.operands) == 1:
                    yield_val = val_map[op.operands[0]]
                elif len(op.operands) > 1:
                    orig = self.tracker.locate("scf.yield")
                    raise UnsupportedConstructError("暂不支持多返回值 scf.yield", orig)
                continue
            if name == "arith.constant":
                orig = self.tracker.locate("arith.constant")
                attr = getattr(op, "value", None)
                if attr is None:
                    attr = op.properties.get("value")
                if attr is None:
                    attr = op.attributes.get("value")
                res = op.results[0]
                if isinstance(attr, IntegerAttr):
                    val = int(attr.value.data)
                    if isinstance(res.type, IndexType):
                        idx_map[res] = IdxConst(val)
                    elif isinstance(res.type, IntegerType) and res.type.width.data == 32:
                        t = self.temp()
                        val_map[res] = t
                        out.append(ConstOp(t, val, 32, orig, dtype="i32"))
                    else:
                        raise UnsupportedConstructError(f"不支持的整型常量类型: {res.type}", orig)
                elif isinstance(attr, FloatAttr) and isinstance(res.type, Float32Type):
                    fval = float(attr.value.data)
                    t = self.temp()
                    val_map[res] = t
                    out.append(ConstOp(t, f32_to_bits(fval), 32, orig, dtype="f32"))
                else:
                    raise UnsupportedConstructError(f"不支持的常量类型或属性: {attr} / {res.type}", orig)
            elif name == "arith.cmpi":
                orig = self.tracker.locate("arith.cmpi")
                pred = _extract_pred(op, _CMPI_PRED_ENUM, "arith.cmpi", orig)
                lhs_op, rhs_op = op.operands[0], op.operands[1]
                res = op.results[0]
                if isinstance(lhs_op.type, IndexType):
                    idx_cond_map[res] = IdxCmp(pred, idx_map[lhs_op], idx_map[rhs_op])
                elif isinstance(lhs_op.type, IntegerType) and lhs_op.type.width.data == 32:
                    t = self.temp()
                    val_map[res] = t
                    out.append(CmpOp(t, pred, val_map[lhs_op], val_map[rhs_op], orig, is_float=False))
                else:
                    raise UnsupportedConstructError(f"不支持的 arith.cmpi 操作数类型: {lhs_op.type}", orig)
            elif name == "arith.cmpf":
                orig = self.tracker.locate("arith.cmpf")
                pred = _extract_pred(op, _CMPF_PRED_ENUM, "arith.cmpf", orig)
                lhs_op, rhs_op = op.operands[0], op.operands[1]
                res = op.results[0]
                if isinstance(lhs_op.type, Float32Type):
                    t = self.temp()
                    val_map[res] = t
                    out.append(CmpOp(t, pred, val_map[lhs_op], val_map[rhs_op], orig, is_float=True))
                else:
                    raise UnsupportedConstructError(f"不支持的 arith.cmpf 操作数类型: {lhs_op.type}", orig)
            elif name == "arith.select":
                orig = self.tracker.locate("arith.select")
                cond_op, true_op, false_op = op.operands[0], op.operands[1], op.operands[2]
                res = op.results[0]
                if _is_supported_scalar_type(res.type):
                    t = self.temp()
                    val_map[res] = t
                    out.append(SelectOp(t, val_map[cond_op], val_map[true_op], val_map[false_op], orig))
                else:
                    raise UnsupportedConstructError(f"不支持的 arith.select 类型: {res.type}", orig)
            elif name in _ARITH_FP_MAP:
                orig = self.tracker.locate(name)
                res = op.results[0]
                lhs_op, rhs_op = op.operands[0], op.operands[1]
                if isinstance(res.type, Float32Type):
                    t = self.temp()
                    val_map[res] = t
                    out.append(BinOp(t, _ARITH_FP_MAP[name], val_map[lhs_op], val_map[rhs_op], orig))
                else:
                    raise UnsupportedConstructError(f"不支持的浮点算术类型: {res.type}", orig)
            elif name in _ARITH_BV_MAP:
                orig = self.tracker.locate(name)
                res = op.results[0]
                lhs_op, rhs_op = op.operands[0], op.operands[1]
                if isinstance(res.type, IndexType) and name in ("arith.addi", "arith.subi", "arith.muli"):
                    op_kind = {"arith.addi": "add", "arith.subi": "sub", "arith.muli": "mul"}[name]
                    idx_map[res] = IdxBinOp(op_kind, idx_map[lhs_op], idx_map[rhs_op])
                elif isinstance(res.type, IntegerType) and res.type.width.data == 1 and name in ("arith.andi", "arith.ori"):
                    if lhs_op in idx_cond_map and rhs_op in idx_cond_map:
                        logic_op = "and" if name == "arith.andi" else "or"
                        idx_cond_map[res] = IdxLogicOp(logic_op, idx_cond_map[lhs_op], idx_cond_map[rhs_op])
                    else:
                        t = self.temp()
                        val_map[res] = t
                        out.append(BinOp(t, _ARITH_BV_MAP[name], val_map[lhs_op], val_map[rhs_op], orig))
                elif isinstance(res.type, IntegerType) and res.type.width.data == 32:
                    t = self.temp()
                    val_map[res] = t
                    out.append(BinOp(t, _ARITH_BV_MAP[name], val_map[lhs_op], val_map[rhs_op], orig))
                else:
                    raise UnsupportedConstructError(f"不支持的算术类型: {res.type}", orig)
            elif name == "memref.alloc":
                orig = self.tracker.locate("memref.alloc")
                res = op.results[0]
                shape, bits, dtype = self._parse_memref_type(res.type, orig)
                bname = f"local_{len(self.buffers)}"
                self.buffers.append(BufferDecl(bname, shape, bits, dtype=dtype, is_local=True))
                self.buf_names[res] = bname
            elif name == "memref.dealloc":
                orig = self.tracker.locate("memref.dealloc")
                mem = op.operands[0]
                out.append(DeallocOp(self.buf_names[mem], orig))
            elif name == "memref.load":
                orig = self.tracker.locate("memref.load")
                mem = op.operands[0]
                indices = op.operands[1:]
                if len(indices) != 2:
                    raise UnsupportedConstructError("仅支持二维 memref.load", orig)
                t = self.temp()
                val_map[op.results[0]] = t
                out.append(LoadOp(t, self.buf_names[mem], idx_map[indices[0]], idx_map[indices[1]], orig))
            elif name == "memref.store":
                orig = self.tracker.locate("memref.store")
                val_ssa = op.operands[0]
                mem = op.operands[1]
                indices = op.operands[2:]
                if len(indices) != 2:
                    raise UnsupportedConstructError("仅支持二维 memref.store", orig)
                out.append(StoreOp(self.buf_names[mem], idx_map[indices[0]], idx_map[indices[1]], val_map[val_ssa], orig))
            elif name == "scf.if":
                orig = self.tracker.locate("scf.if")
                cond_ssa = op.operands[0]
                if len(op.results) > 1:
                    raise UnsupportedConstructError("暂不支持多返回值 scf.if", orig)
                then_stmts, then_yield = self.lower_block(
                    op.regions[0].block, dict(idx_map), dict(val_map), dict(idx_cond_map)
                )
                else_stmts: List[Stmt] = []
                else_yield: Optional[str] = None
                if len(op.regions) > 1 and len(op.regions[1].blocks) > 0:
                    else_stmts, else_yield = self.lower_block(
                        op.regions[1].block, dict(idx_map), dict(val_map), dict(idx_cond_map)
                    )
                res_tmp: Optional[str] = None
                if len(op.results) == 1:
                    res = op.results[0]
                    if not _is_supported_scalar_type(res.type):
                        raise UnsupportedConstructError(f"不支持的 scf.if 返回类型: {res.type}", orig)
                    res_tmp = self.temp()
                    val_map[res] = res_tmp
                if cond_ssa in idx_cond_map:
                    out.append(
                        IfOp(
                            cond_idx=idx_cond_map[cond_ssa],
                            cond_val=None,
                            then_body=tuple(then_stmts),
                            else_body=tuple(else_stmts),
                            origin=orig,
                            result=res_tmp,
                            then_yield=then_yield,
                            else_yield=else_yield,
                        )
                    )
                elif cond_ssa in val_map:
                    out.append(
                        IfOp(
                            cond_idx=None,
                            cond_val=val_map[cond_ssa],
                            then_body=tuple(then_stmts),
                            else_body=tuple(else_stmts),
                            origin=orig,
                            result=res_tmp,
                            then_yield=then_yield,
                            else_yield=else_yield,
                        )
                    )
                else:
                    raise UnsupportedConstructError("scf.if 条件来自未建模的 SSA 值", orig)
            elif name == "scf.for":
                orig = self.tracker.locate("scf.for")
                lb, ub, step = op.operands[0], op.operands[1], op.operands[2]
                if len(op.operands) > 3:
                    raise UnsupportedConstructError("暂不支持带 iter_args 的 scf.for", orig)
                body_block = op.regions[0].block
                iv_ssa = body_block.args[0]
                iv_name = f"iv_{self._counter}"
                self._counter += 1
                child_idx = dict(idx_map)
                child_idx[iv_ssa] = IdxVar(iv_name)
                body_stmts, _ = self.lower_block(body_block, child_idx, dict(val_map), dict(idx_cond_map))
                out.append(ForOp(iv_name, idx_map[lb], idx_map[ub], idx_map[step], tuple(body_stmts), orig))
            elif name in ("accel.config", "accel.compute", "accel.release"):
                orig = self.tracker.locate(name)
                out.append(ProtocolOp(name.split(".")[1], orig))
            else:
                orig = self.tracker.locate(name)
                raise UnsupportedConstructError(f"未建模的 MLIR 算子: {name}", orig)
        return out, yield_val


def parse_mlir(path: Path) -> Program:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    ctx = _build_context()
    try:
        module = Parser(ctx, text, name=path.name).parse_module()
    except Exception as exc:
        raise UnsupportedConstructError(f"MLIR 解析失败: {exc}", Origin(path.name, 1)) from exc

    funcs = [op for op in module.body.block.ops if op.name == "func.func"]
    if len(funcs) != 1:
        raise UnsupportedConstructError("MLIR 模块必须包含且仅包含一个 func.func", Origin(path.name, 1))
    fn = funcs[0]
    fn_name = fn.sym_name.data if hasattr(fn, "sym_name") else path.stem
    lower = _MlirLowering(path.name, lines)
    entry = fn.body.block
    orig_fn = lower.tracker.locate("func.func")
    for idx, arg in enumerate(entry.args):
        shape, bits, dtype = lower._parse_memref_type(arg.type, orig_fn)
        bname = f"arg{idx}"
        lower.buffers.append(BufferDecl(bname, shape, bits, dtype=dtype, is_local=False))
        lower.buf_names[arg] = bname

    body, _ = lower.lower_block(entry, {}, {}, {})
    return Program(name=fn_name, source_file=path.name, buffers=lower.buffers, body=body)

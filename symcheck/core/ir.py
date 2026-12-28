"""统一中间表示（Unified IR）：将异构 TIR 与 MLIR 规约到同一套核心语义节点。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

from .errors import Origin


@dataclass(frozen=True)
class BufferDecl:
    name: str
    shape: Tuple[int, int]
    bits: int = 32
    dtype: str = "i32"  # "i32" | "f32"
    is_local: bool = False  # True 表示局部未初始化分配（memref.alloc / T.alloc_buffer）


# 索引表达式（用于具体化循环边界和数组下标计算，支持 Tiling 如 bi + ii）
@dataclass(frozen=True)
class IdxConst:
    value: int


@dataclass(frozen=True)
class IdxVar:
    name: str


@dataclass(frozen=True)
class IdxBinOp:
    op: str  # "add", "sub", "mul"
    lhs: IndexExpr
    rhs: IndexExpr


IndexExpr = Union[IdxConst, IdxVar, IdxBinOp]


@dataclass(frozen=True)
class IdxCmp:
    pred: str  # "eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"
    lhs: IndexExpr
    rhs: IndexExpr


@dataclass(frozen=True)
class IdxLogicOp:
    op: str  # "and", "or"
    lhs: IdxCond
    rhs: IdxCond


IdxCond = Union[IdxCmp, IdxLogicOp]


def eval_index(expr: IndexExpr, env: dict[str, int]) -> int:
    if isinstance(expr, IdxConst):
        return expr.value
    if isinstance(expr, IdxVar):
        if expr.name not in env:
            raise KeyError(f"未定义的索引变量: {expr.name}")
        return env[expr.name]
    if isinstance(expr, IdxBinOp):
        l = eval_index(expr.lhs, env)
        r = eval_index(expr.rhs, env)
        if expr.op == "add":
            return l + r
        if expr.op == "sub":
            return l - r
        if expr.op == "mul":
            return l * r
    raise ValueError(f"未知索引表达式: {expr}")


def eval_index_cond(cond: IdxCond, env: dict[str, int]) -> bool:
    if isinstance(cond, IdxLogicOp):
        if cond.op == "and":
            return eval_index_cond(cond.lhs, env) and eval_index_cond(cond.rhs, env)
        if cond.op == "or":
            return eval_index_cond(cond.lhs, env) or eval_index_cond(cond.rhs, env)
        raise ValueError(f"未知索引逻辑运算: {cond.op}")
    l = eval_index(cond.lhs, env)
    r = eval_index(cond.rhs, env)
    if cond.pred == "eq":
        return l == r
    if cond.pred == "ne":
        return l != r
    if cond.pred in ("slt", "ult"):
        return l < r
    if cond.pred in ("sle", "ule"):
        return l <= r
    if cond.pred in ("sgt", "ugt"):
        return l > r
    if cond.pred in ("sge", "uge"):
        return l >= r
    raise ValueError(f"未知索引比较谓词: {cond.pred}")


# 数据操作与生命周期语句
@dataclass(frozen=True)
class ConstOp:
    result: str
    value: int  # 若 dtype == "f32"，存 32-bit IEEE-754 无符号比特串
    bits: int
    origin: Origin
    dtype: str = "i32"


@dataclass(frozen=True)
class LoadOp:
    result: str
    buffer: str
    row: IndexExpr
    col: IndexExpr
    origin: Origin


@dataclass(frozen=True)
class StoreOp:
    buffer: str
    row: IndexExpr
    col: IndexExpr
    value: str
    origin: Origin


@dataclass(frozen=True)
class DeallocOp:
    buffer: str
    origin: Origin


@dataclass(frozen=True)
class BinOp:
    result: str
    # 支持 11 种 32 位位向量算子 + 3 种 IEEE-754 f32 浮点算子（fp_add/fp_sub/fp_mul）
    op: str
    lhs: str
    rhs: str
    origin: Origin


@dataclass(frozen=True)
class CmpOp:
    result: str
    pred: str  # 整型 eq/ne/slt/sle/sgt/sge/ult/ule/ugt/uge 或浮点 oeq/ogt/oge/olt/ole/one
    lhs: str
    rhs: str
    origin: Origin
    is_float: bool = False


@dataclass(frozen=True)
class SelectOp:
    result: str
    cond: str
    true_val: str
    false_val: str
    origin: Origin


@dataclass(frozen=True)
class ProtocolOp:
    action: str  # "config", "compute", "release"
    origin: Origin


@dataclass(frozen=True)
class IfOp:
    cond_idx: Optional[IdxCond]
    cond_val: Optional[str]
    then_body: Tuple[Stmt, ...]
    else_body: Tuple[Stmt, ...]
    origin: Origin
    result: Optional[str] = None
    then_yield: Optional[str] = None
    else_yield: Optional[str] = None


@dataclass(frozen=True)
class ForOp:
    iv: str
    start: IndexExpr
    stop: IndexExpr
    step: IndexExpr
    body: Tuple[Stmt, ...]
    origin: Origin


Stmt = Union[
    ConstOp,
    LoadOp,
    StoreOp,
    DeallocOp,
    BinOp,
    CmpOp,
    SelectOp,
    ProtocolOp,
    IfOp,
    ForOp,
]


@dataclass
class Program:
    name: str
    source_file: str
    buffers: List[BufferDecl] = field(default_factory=list)
    body: List[Stmt] = field(default_factory=list)

    @property
    def arg_buffers(self) -> List[BufferDecl]:
        return [b for b in self.buffers if not b.is_local]

    @property
    def output_buffer(self) -> BufferDecl:
        args = self.arg_buffers
        if not args:
            raise ValueError("程序缺少参数缓冲区")
        return args[-1]

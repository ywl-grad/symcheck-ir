"""单元测试：SymbolicMemory 全生命周期内存安全与 ProtocolChecker 三态硬件协议状态机。"""

from __future__ import annotations
import pytest

from symcheck.core.errors import MemoryViolationError, Origin, ProtocolViolationError
from symcheck.core.expr_graph import ExprGraph
from symcheck.core.ir import BufferDecl
from symcheck.core.memory import SymbolicMemory
from symcheck.core.protocol import ProtocolChecker


def test_memory_oob_uninit_uaf_double_free_and_invalid_dealloc():
    g = ExprGraph()
    mem = SymbolicMemory(g)
    arg_buf = BufferDecl("arg0", (2, 2), 32, is_local=False)
    loc_buf = BufferDecl("tmp", (2, 2), 32, is_local=True)
    mem.register_buffer(arg_buf, arg_index=0)
    mem.register_buffer(loc_buf, arg_index=None)

    # 1. 越界访问 (OOB)
    with pytest.raises(MemoryViolationError) as exc_oob:
        mem.load("arg0", 2, 0, Origin("test.mlir", 5))
    assert exc_oob.value.code == "OUT_OF_BOUNDS"

    # 2. 局部缓冲区未初始化读取 (UNINITIALIZED_READ)
    with pytest.raises(MemoryViolationError) as exc_uninit:
        mem.load("tmp", 0, 0, Origin("test.mlir", 6))
    assert exc_uninit.value.code == "UNINITIALIZED_READ"

    # 3. 写入后可正常读取
    val = g.const(42)
    mem.store("tmp", 0, 0, val, Origin("test.mlir", 7))
    assert mem.load("tmp", 0, 0, Origin("test.mlir", 8)).id == val.id

    # 4. 释放后使用 (USE_AFTER_FREE)
    mem.dealloc("tmp", Origin("test.mlir", 9))
    with pytest.raises(MemoryViolationError) as exc_uaf:
        mem.load("tmp", 0, 0, Origin("test.mlir", 10))
    assert exc_uaf.value.code == "USE_AFTER_FREE"

    # 5. 双重释放 (DOUBLE_FREE)
    with pytest.raises(MemoryViolationError) as exc_df:
        mem.dealloc("tmp", Origin("test.mlir", 11))
    assert exc_df.value.code == "DOUBLE_FREE"

    # 6. 非法释放函数参数缓冲区 (INVALID_DEALLOC)
    with pytest.raises(MemoryViolationError) as exc_inv:
        mem.dealloc("arg0", Origin("test.mlir", 12))
    assert exc_inv.value.code == "INVALID_DEALLOC"


def test_protocol_state_machine_lifecycle():
    # 正常配置 -> 计算 -> 释放 -> 再次复用
    p = ProtocolChecker()
    p.step("config", Origin("p.mlir", 1))
    p.step("compute", Origin("p.mlir", 2))
    p.step("release", Origin("p.mlir", 3))
    p.step("config", Origin("p.mlir", 4))
    p.step("release", Origin("p.mlir", 5))
    p.finalize(Origin("p.mlir", 6))
    assert p.state == "RELEASED"

    # 未配置即计算
    p2 = ProtocolChecker()
    with pytest.raises(ProtocolViolationError) as e1:
        p2.step("compute", Origin("p.mlir", 2))
    assert e1.value.code == "COMPUTE_WITHOUT_CONFIG"

    # 重复配置
    p3 = ProtocolChecker()
    p3.step("config", Origin("p.mlir", 1))
    with pytest.raises(ProtocolViolationError) as e2:
        p3.step("config", Origin("p.mlir", 2))
    assert e2.value.code == "DOUBLE_CONFIG"

    # 结束未释放
    p4 = ProtocolChecker()
    p4.step("config", Origin("p.mlir", 1))
    with pytest.raises(ProtocolViolationError) as e3:
        p4.finalize(Origin("p.mlir", 10))
    assert e3.value.code == "MISSING_RELEASE"

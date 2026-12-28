"""单元测试：ExprGraph 位向量原语、Hash-Consing、AC 规范化签名、cmp/ITE 与反例求值轨迹。"""

from __future__ import annotations
import pytest

from symcheck.core.errors import Origin
from symcheck.core.expr_graph import ExprGraph


def test_hash_consing_and_structural_signature():
    g = ExprGraph()
    a1 = g.sym("arg0[0,0]")
    a2 = g.sym("arg0[0,0]")
    assert a1.id == a2.id

    b = g.sym("arg1[0,0]")
    s1 = g.binary("bv_add", a1, b)
    s2 = g.binary("bv_add", a2, b)
    assert s1.id == s2.id
    assert s1.signature == ("bv_add", "i32", 32, ("sym", "i32", 32, "arg0[0,0]"), ("sym", "i32", 32, "arg1[0,0]"))


def test_canonical_commutativity_and_associativity():
    g1 = ExprGraph()
    a1, b1, c1 = g1.sym("arg0[0,0]"), g1.sym("arg1[0,0]"), g1.sym("arg2[0,0]")
    z1 = g1.const(0)
    # (((0 + a) + b) + c)
    e1 = g1.binary("bv_add", g1.binary("bv_add", g1.binary("bv_add", z1, a1), b1), c1)

    g2 = ExprGraph()
    a2, b2, c2 = g2.sym("arg0[0,0]"), g2.sym("arg1[0,0]"), g2.sym("arg2[0,0]")
    # (c + (b + a))
    e2 = g2.binary("bv_add", c2, g2.binary("bv_add", b2, a2))

    assert e1.signature != e2.signature
    assert g1.canonical_signature(e1) == g2.canonical_signature(e2)


def test_canonical_identity_absorbing_and_constant_folding():
    g = ExprGraph()
    a = g.sym("arg0[0,0]")
    # a * 1 + 0 == a
    e_id = g.binary("bv_add", g.binary("bv_mul", a, g.const(1)), g.const(0))
    assert g.canonical_signature(e_id) == g.canonical_signature(a)

    # a * 0 == 0
    e_zero = g.binary("bv_mul", a, g.const(0))
    assert g.canonical_signature(e_zero) == ("const", "i32", 32, 0)

    # a & 0 == 0, a | 0xFFFFFFFF == 0xFFFFFFFF
    assert g.canonical_signature(g.binary("bv_and", a, g.const(0))) == ("const", "i32", 32, 0)
    assert g.canonical_signature(g.binary("bv_or", a, g.const(-1))) == ("const", "i32", 32, 0xFFFFFFFF)

    # min(a, a) == a
    assert g.canonical_signature(g.binary("bv_smin", a, a)) == g.canonical_signature(a)

    # 32-bit wraparound constant folding: (a + 0xFFFFFFFF) + 1 == a
    e_wrap = g.binary("bv_add", g.binary("bv_add", a, g.const(0xFFFFFFFF)), g.const(1))
    assert g.canonical_signature(e_wrap) == g.canonical_signature(a)


def test_canonical_preserves_non_commutative_ops():
    g = ExprGraph()
    a, b = g.sym("arg0[0,0]"), g.sym("arg1[0,0]")
    sub_ab = g.binary("bv_sub", a, b)
    sub_ba = g.binary("bv_sub", b, a)
    assert g.canonical_signature(sub_ab) != g.canonical_signature(sub_ba)

    shl_ab = g.binary("bv_shl", a, b)
    shl_ba = g.binary("bv_shl", b, a)
    assert g.canonical_signature(shl_ab) != g.canonical_signature(shl_ba)


def test_cmp_ite_and_counterexample_trace():
    g = ExprGraph()
    a = g.sym("arg0[0,0]")
    zero = g.const(0)
    cond = g.cmp("sgt", a, zero, Origin("t.mlir", 10))
    relu = g.ite(cond, a, zero, Origin("t.mlir", 11))

    trace_pos = g.eval_counterexample_trace(relu, {"arg0[0,0]": 5})
    assert trace_pos[-1]["op"] == "bv_ite"
    assert trace_pos[-1]["value"] == 5
    assert trace_pos[-1]["origin"] == "t.mlir:11"

    trace_neg = g.eval_counterexample_trace(relu, {"arg0[0,0]": -3})
    assert trace_neg[-1]["value"] == 0
    assert " ? " in g.format_expr(relu)

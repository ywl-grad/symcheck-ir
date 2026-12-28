"""SymCheck-IR 命令行入口：支持单用例验证、三级快速路径控制、反例 DAG 计算链打印与 JSON 诊断输出。"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from symcheck.solver.z3_checker import check_equivalence


def main() -> int:
    parser = argparse.ArgumentParser(description="SymCheck-IR: 混合符号张量编译翻译验证工具")
    parser.add_argument("--source", type=Path, required=True, help="源程序路径（.tir 或 .mlir）")
    parser.add_argument("--target", type=Path, required=True, help="目标程序路径（.mlir 或 .tir）")
    parser.add_argument(
        "--fast-path",
        choices=("off", "structural", "canonical"),
        default="canonical",
        help="快速路径模式：off（全 Z3）/ structural（字面结构）/ canonical（AC/C 规范化，默认）",
    )
    parser.add_argument(
        "--fp-mode",
        choices=("ieee", "bit_exact"),
        default="ieee",
        help="浮点等价性判定口径：ieee（+0.0==-0.0 且双 NaN 等价，默认）/ bit_exact（逐比特一致）",
    )
    parser.add_argument("--no-fast-path", action="store_true", help="关闭快速路径（等价于 --fast-path off）")
    parser.add_argument("--timeout", type=int, default=5000, help="Z3 单格求解超时（毫秒）")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结构化诊断报告（适配 Agent 消费）")
    args = parser.parse_args()

    mode = "off" if args.no_fast_path else args.fast_path
    report = check_equivalence(
        args.source,
        args.target,
        fast_path_mode=mode,
        fp_mode=args.fp_mode,
        timeout_ms=args.timeout,
    )

    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"[{report.status}] {report.detail}")
        if report.location:
            print(f"  定位: {report.location}")
        print(
            f"  统计: mode={report.fast_path_mode}, cells={report.total_cells}, dag_c00={report.dag_nodes_c00}, "
            f"fast_path={report.fast_path_hits} (struct={report.structural_hits}, canon={report.canonical_hits}), "
            f"z3_calls={report.z3_calls}, time={report.total_ms:.2f} ms"
        )
        if report.counterexample:
            ce = report.counterexample
            print(f"  反例输入(非零项): {ce['nonzero_inputs']}")
            print(f"  源表达式: {ce['src_expr']}")
            print(f"  目标表达式: {ce['tgt_expr']}")
            if ce.get("tgt_dag_trace"):
                print("  目标端反例 DAG 中间求值链（末 4 步）:")
                for step in ce["tgt_dag_trace"][-4:]:
                    print(
                        f"    #{step['node_id']} {step['op']}({step['lhs']}, {step['rhs']}) "
                        f"= {step['value']}  @ {step['origin']}"
                    )

    return 0 if report.status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

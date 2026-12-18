# SymCheck-IR

**面向张量编译器降级的混合符号翻译验证与位精确反例定位工具**（CS60027.01 程序分析课程 Final Report 配套实验仓库）。

SymCheck-IR 读入高层张量 IR（类 TileLang/TVM TIR）与降级后的中端 MLIR（`func`/`scf`/`memref`/`arith` 及加速协议原语），通过**双前端统一 IR 规约 → 混合具体-符号执行与内存/协议状态机检查 → 结构快速路径（Fast-Path）与按需 Z3 `QF_BV` 位向量求解**，在给定静态形状下证明语义等价性，或输出最小反例与精确 MLIR 行号定位。

## 目录结构

```text
symcheck-ir/
├── symcheck/
│   ├── core/          # 统一 IR、符号计算图 DAG、符号内存、3 态协议状态机、执行器
│   ├── frontends/     # Python-AST TIR 前端、xDSL MLIR 前端（含源码行号追踪）
│   ├── solver/        # 结构快速路径 + Z3 QF_BV 按需求解与最小反例生成
│   └── cli.py         # 单用例验证命令行入口
├── benchmarks/        # 22 组评测用例（G1 合法变换 / G2 语义错误 / G3 内存与协议 / G4 边界）
├── scripts/
│   ├── generate_benchmarks.py  # 测试集生成脚本
│   └── run_eval.py             # 全量评测与多规模 Fast-Path 消融脚本
├── results/           # 实验输出 CSV / JSON
├── run_eval.sh        # 一键复现脚本
└── requirements.txt   # 纯 Python 依赖（xdsl, z3-solver）
```

## 环境安装（Instruction Manual）

仅需 **Python 3.10+**，无需编译 LLVM 或额外系统依赖：

```bash
# 方式一：使用 venv + pip
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 方式二：使用 uv（推荐，速度更快）
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

## 一键复现全部实验

执行以下命令即可自动跑完 **22 组基准测试用例** 以及 **2×2 ~ 16×16 多规模 Fast-Path 消融实验**，并在终端打印汇总表、输出 `results/benchmark_results.csv` 与 `results/scaling_ablation.csv`：

```bash
bash run_eval.sh
```

## 单用例命令行用法

```bash
# 验证循环分块（Tiling）GEMM 等价性
python -m symcheck --source benchmarks/g1_valid/06_gemm_tiled/source.tir \
                   --target benchmarks/g1_valid/06_gemm_tiled/target.mlir

# 检测 GEMM B 矩阵转置错位 Bug 并输出最小反例与行号
python -m symcheck --source benchmarks/g2_semantic_bugs/08_bug_gemm_transpose_b/source.tir \
                   --target benchmarks/g2_semantic_bugs/08_bug_gemm_transpose_b/target.mlir --json
```

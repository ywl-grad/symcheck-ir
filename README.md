# SymCheck-IR (v2.0)

**面向张量编译器降级的混合符号翻译验证与位精确反例定位工具**（CS60027.01 程序分析课程 Final Report 配套实验仓库）。

SymCheck-IR 读入高层张量 IR（类 TileLang/TVM TIR）与降级后的中端 MLIR（`func`/`scf`/`memref`/`arith` 及加速协议原语），通过**双前端统一 IR 规约 → 混合具体-符号执行与内存/协议状态机检查 → 结构快速路径（Fast-Path）与按需 Z3 `QF_BV` 位向量求解**，在给定静态形状下证明语义等价性，或输出小整数可读反例、DAG 中间求值追踪、精确 MLIR 行号定位以及面向 AI Agent 闭环修复的 `--json` 结构化诊断。

## 核心特性（v2.0）

- **11 种位向量原语 + IEEE-754 `f32` 浮点与条件控制流**：覆盖 32 位整型算术/位运算/移位/极值、单精度浮点算术与比较（`addf`/`subf`/`mulf`/`cmpf`）以及 `scf.if`/`arith.cmpi`/`arith.select` 条件分支与符号 `ITE` 合并，按需自动在 Z3 `QF_BV` 与 `QF_FP` 间切换（支持 `--fp-mode ieee|bit_exact` 双口径）。
- **全生命周期内存与协议安全分析**：在符号内存池中显式追踪越界访问（OOB）、未初始化读取（Uninit）、释放后使用（`memref.dealloc` / UAF）及双重释放（Double-Free）；结合 3 态加速器协议状态机拦截未释放锁、未配置即计算与重复配置等状态违例。
- **三级快速路径 + 两阶段可读反例 + DAG 求值追踪**：依次执行字面结构签名（`Structural-FP`）与语义保真规范化签名（`Canonical-FP`：整型 $O(K\log K)$ AC 拍平，浮点严格仅做交换律排序防止结合律误判）；不等价时自动回退 Z3 求解可读反例并自底向上回放带行号的 DAG 求值轨迹。
- **Agent-in-the-loop `--json` 诊断输出**：支持一键导出包含状态码、反例输入、源/目标表达式、DAG 求值轨迹与行号的结构化 JSON，便于下游 LLM/Agent 自动定位与修复编译器降级缺陷。

## 目录结构

```text
symcheck-ir/
├── symcheck/
│   ├── core/          # 统一 IR（含 DeallocOp 与 11 种位向量算子）、DAG、符号内存（含 UAF）、协议状态机、执行器
│   ├── frontends/     # Python-AST TIR 前端、xDSL MLIR 前端（含源码行号追踪）
│   ├── solver/        # 结构快速路径 + Z3 QF_BV 按需求解、小整数反例搜索与 DAG 求值轨迹
│   └── cli.py         # 单用例验证命令行入口（支持人类可读输出与 --json）
├── benchmarks/        # 28 组评测用例（G1 9 组 / G2 9 组 / G3 6 组 / G4 4 组）
├── scripts/
│   ├── generate_benchmarks.py  # 28 组测试集生成脚本
│   └── run_eval.py             # 全量评测 + 梯度 A（2x2~32x32 消融）+ 梯度 B（K=4~512 深度压测）
├── results/           # 实验输出 CSV / JSON（benchmark_results / scaling_ablation / k_depth_scaling）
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

## 一键复现全部实验与单元测试

执行以下命令即可自动跑完 **41 组基准测试用例**、**梯度 A（2×2 ~ 32×32 三级 Fast-Path 消融）** 以及 **梯度 B（固定 4×4 输出、K=4 ~ 512 归约深度与峰值内存压测）**，并在终端打印汇总表、输出 `results/benchmark_results.csv`、`results/scaling_ablation.csv` 与 `results/k_depth_scaling.csv`：

```bash
bash run_eval.sh
```

运行单元测试套件（需安装 `pytest`）：

```bash
pytest -v
```

## 单用例命令行用法

```bash
# 验证循环分块（Tiling）与非对齐尺寸（6x5x7）GEMM 等价性
python -m symcheck.cli --source benchmarks/g1_valid/06_gemm_tiled/source.tir \
                       --target benchmarks/g1_valid/06_gemm_tiled/target.mlir

# 检测 GEMM B 矩阵转置错位 Bug 并输出最小反例、DAG 求值轨迹与行号
python -m symcheck.cli --source benchmarks/g2_semantic_bugs/11_bug_gemm_transpose_b/source.tir \
                       --target benchmarks/g2_semantic_bugs/11_bug_gemm_transpose_b/target.mlir

# 检测减法操作数颠倒 Bug 并以 --json 导出面向 Agent 的结构化诊断
python -m symcheck.cli --source benchmarks/g2_semantic_bugs/18_bug_sub_operand_order/source.tir \
                       --target benchmarks/g2_semantic_bugs/18_bug_sub_operand_order/target.mlir --json
```

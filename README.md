# MutKill

> **真实开源库变异测试基准 · 6 类 AST 变异算子 · AST 反作弊门禁 · Gate-3 等价声明证伪 · 600 次零回退实测**
>
> Mutation testing triage, AST anti-cheat gate, Gate-3 equivalent-mutant auditing (`cross-model witness` + `Hypothesis`), and PR-grade unit-test synthesis benchmark on **7 pinned high-star pure-Python open-source repositories**.

- **🌐 在线交互报告（GitHub Pages）**：[https://march7th0.github.io/mutkill/](https://march7th0.github.io/mutkill/)（离线零 CDN）

---

## 30 秒看懂：它是什么、不是什么、有什么用

- **它是什么**：
  很多开源项目测试覆盖率看着很高，其实藏着盲区——比如你偷偷把代码里的 `<` 改成 `<=`，原有测试照样全绿（这叫**存活变异体**）。**MutKill** 从 7 个知名纯 Python 开源库里自动挖出 **150 个真实测试盲区**，让 4 档 MiniMax 模型共跑 **600 局**写单元测试去“抓虫”，并用反作弊门禁挡掉 `mock` / `skip` 等偷懒写法。
- **它不是什么**：
  它**不是**通用 CI 变异测试插件（不替代 `mutmut` / `cosmic-ray`）。
- **它有什么用**：
  实测发现了一个很反直觉的省钱结论：**`MiniMax-M4 --effort low` 是帕累托冠军**——击杀率 **`73.3% (110/150)`** 与 `M4-high` (`71.3%`) 打平，但每抓一个虫子的 Token 成本只有 `M3.1-Flash` 的 **1 / 3.65**。

## 详情与核心发现 (TL;DR)

很多高覆盖率的开源库依然藏着「测试盲区」：悄悄把代码里的 `<` 改成 `<=`、`+` 改成 `-`，原有全部测试仍能全绿通过（**存活变异体 / surviving mutant**）。MutKill 从 **7 个固定 commit SHA 的知名纯 Python 开源库**中机械挖掘出 **150 个真实存活变异体**，让 **4 个零静默回退（zero-fallback）的原生 M Plan 配置**编写可直接提 PR 的 `pytest` 单元测试，并通过三道机械门禁打分：

1. **Gate 1 · AST 反作弊门禁**（拦截 `os`/`sys`/`pathlib`/`inspect`/`ast`/`mock`/`monkeypatch`/`skip`/`xfail`、`open`/`eval`/`exec`、宽泛 `except: pass`）
2. **Gate 2 · 隔离执行 Oracle**（原库连续通过 **3/3** 次防抖 + 隔离变异副本触发非零测试失败 **`rc=1`**，排除语法/收集/超时错误）
3. **Gate 3 · 等价声明审查**（任何 `EQUIVALENT` 声明先做交叉模型反例证伪，再用 `Hypothesis` 差分检查复核）

### 核心发现（600/600 次评估，累计 `5,754,900` tokens，0 次基础设施/回退错误，0 静默回退）

| 实验组 | 击杀 / 总数 | 击杀率 (Wilson 95% CI) | 声称等价 | 虚假等价 | 反作弊拦截 | 升级至 M4 | 均值 Token | 每次击杀 Token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`minimax-m4-low`** (`--effort low`) | **110 / 150** | **73.3%** `[65.7%, 79.8%]` | 13 | 3 | 5 | 0 | **5,547** | **7,564** |
| **`minimax-m4-high`** (`--effort high`) | 107 / 150 | 71.3% `[63.6%, 78.0%]` | 11 | **2** | 5 | 0 | 8,051 | 11,286 |
| `cascade_flash_to_m4` (Flash → M4-high) | 87 / 150 | 58.0% `[50.0%, 65.6%]` | 16 | 6 | 9 | 83 | 9,863 | 17,005 |
| `minimax-m3.1-flash` (`thinking`) | 81 / 150 | 54.0% `[46.0%, 61.8%]` | 14 | 6 | 11 | 0 | 14,905 | 27,601 |

- **反直觉帕累托冠军：`MiniMax-M4 --effort low` 整体综合最优（击杀率持平 `M4-high` 且显著省 Token）**
  - 相比 `MiniMax-M3.1-Flash`（thinking 变体）：**+19.3 个百分点**（`73.3%` vs `54.0%`，Fisher 精确双侧检验 **`p = 7.405e-04`**，配对 McNemar **`p = 2.43e-06`**），每次击杀 Token 消耗仅为对方的 **1 / 3.65**（`7,564` vs `27,601`；扣除缓存读取后为 **1 / 4.03**）。
  - 相比 `MiniMax-M4 --effort high`：击杀率统计持平（`73.3%` vs `71.3%`，Fisher `p = 0.7964`，McNemar `p = 0.678`），平均 Token 减少 **31.1%**（`5,547` vs `8,051`）；但 `M4-high` 虚假等价声明略少（`2` vs `3`），且在 `AOR` 算子上更高（`25/29` vs `23/29`）。
  - 相比朴素级联 `cascade_flash_to_m4`（先用 Flash，失败/声称等价再升 M4-high）：直接上 `M4-low` 反而高出 **+15.3 个百分点**（Fisher **`p = 7.325e-03`**，McNemar **`p = 2.94e-04`**），且省下 **43.8%** Token。主因是 `M3.1-Flash` 首轮思考开销过大且在 Turn 2 更频繁出现 `no_test_output`（`m3.1-flash`: `27/150`、`cascade`: `13/150`、`m4-high`: `1/150`、`m4-low`: `0/150`），触发的反作弊拦截试次也更多（`11` vs `5`；注：虚假等价 `6` vs `3` 单独比较不显著，`p = 0.5011`）。
- **126 / 150** 个上游全绿测试漏掉的变异体被**至少一组成功击杀**（其中 **105 / 150** 被 **≥2 组**独立击杀）；余下 **24** 个未被任何组击杀（**14** 个至少被一组声称 `EQUIVALENT`，**10** 个未声称等价、仅未击杀；另有 `orig_failed` 占每组未击杀中的 `22–23/150`）。
- **Gate-3 等价声明审查**：分臂合计 `54` 次 `EQUIVALENT` 声明（其中虚假等价 `3+2+6+6=17` 次），去重后对应 **27** 个唯一变异体；其中 **13 / 27（48.1%）** 被其他组的真实击杀测试机械证伪为「偷懒假等价」；其余 **14** 个经 `Hypothesis` 差分检查（80 examples/mutant）均未在黑盒预算内触发反例（**0** 个 refutation，如实保留边界）。
- **AST 反作弊门禁**共在 **30 / 600 个试次**中触发拦截（`5 + 5 + 9 + 11 = 30`；按拦截草稿事件累计 **34 次**：`5 + 5 + 11 + 13`）。

> **🌐 在线交互报告（GitHub Pages）**：[https://march7th0.github.io/mutkill/](https://march7th0.github.io/mutkill/)（默认简体中文，支持 `中文 / English` 切换，含 Cost-vs-Kill 帕累托散点图、分仓库柱状图、精选 Diff + 真实击杀测试浏览器、Fisher 显著性表与 Gate-3 审计明细）
> 离线本地副本：[`benchmark/results/report.html`](benchmark/results/report.html)（克隆后双击打开；GitHub 网页直接点击仅显示源码） · 机器核验原始数据：[`benchmark/results/results.json`](benchmark/results/results.json)

---

## 固定 SHA 的 7 个真实开源靶库

所有靶库均为 MIT / BSD-3-Clause 纯 Python 开源库（运行时克隆至外部缓存目录，不直接 vendoring 源码；完整许可证文本与 commit SHA 见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) 与 [`dataset/targets.json`](dataset/targets.json)）：

| 仓库 | Pinned SHA | 许可证 | 选中存活变异体 | `m4-low` | `m4-high` | `cascade` | `m3.1-flash` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `hukkin/tomli` | `43a86ade8b79` | MIT | 9 | 6/9 (67%) | 6/9 (67%) | 5/9 (56%) | 4/9 (44%) |
| `pallets/itsdangerous` | `672971d66a2e` | BSD-3-Clause | 6 | 5/6 (83%) | 5/6 (83%) | 5/6 (83%) | 3/6 (50%) |
| `python-semver/python-semver` | `982606660ee2` | BSD-3-Clause | 30 | 25/30 (83%) | 25/30 (83%) | 23/30 (77%) | 23/30 (77%) |
| `tkem/cachetools` | `e1d6511a04d6` | MIT | 17 | 9/17 (53%) | 9/17 (53%) | 7/17 (41%) | 6/17 (35%) |
| `jmespath/jmespath.py` | `2812594e69d4` | MIT | 30 | 25/30 (83%) | 26/30 (87%) | 17/30 (57%) | 17/30 (57%) |
| `lepture/mistune` | `f7ec702edfc1` | BSD-3-Clause | 29 | **19/29 (66%)** | 16/29 (55%) | 9/29 (31%) | 9/29 (31%) |
| `mahmoud/boltons` | `d31d821d56c8` | BSD-3-Clause | 29 | 21/29 (72%) | 20/29 (69%) | 21/29 (72%) | 19/29 (66%) |

### 按 AST 变异算子拆解

| 算子 | 含义 | `m4-low` | `m4-high` | `cascade` | `m3.1-flash` |
| --- | --- | ---: | ---: | ---: | ---: |
| `LCR` | 逻辑连接符替换（`and` ↔ `or`） | **18/20 (90%)** | 16/20 (80%) | 16/20 (80%) | 15/20 (75%) |
| `CRP` | 常量边界值替换（`n` → `n+1`） | **29/34 (85%)** | **29/34 (85%)** | 21/34 (62%) | 19/34 (56%) |
| `AOR` | 算术运算符替换（`+` ↔ `-`, `*` ↔ `//` 等） | 23/29 (79%) | **25/29 (86%)** | 16/29 (55%) | 15/29 (52%) |
| `UOI` | 一元逻辑取反 / 去反 | **16/24 (67%)** | **16/24 (67%)** | 15/24 (62%) | 14/24 (58%) |
| `ROR` | 关系运算符替换（`<` ↔ `<=`, `==` ↔ `!=` 等） | **21/32 (66%)** | 19/32 (59%) | 17/32 (53%) | 16/32 (50%) |
| `BCR` | 布尔常量 / `break` ↔ `continue` | **3/11 (27%)** | 2/11 (18%) | 2/11 (18%) | 2/11 (18%) |

---

## 坦诚的工程边界与方法论说明

1. **零静默回退与严格校验（Zero-Fallback Provenance）**：试跑期间我们发现 `mcode exec --model minimax/DeepSeek-Flash` 在当前运行时目录中会触发 `runtime_fallback` 被静默替换为 `minimax/MiniMax-M3.1-Flash`（`requested_model_not_in_runtime_catalog`）。因此我们在正式运行前移除了该组，改为 4 个原生零回退配置，并在 `runner.py` 与 `verify_results.py` 中硬性断言 `modelReplacement` 为空、每轮 `turn_actual_models` 非空且严格等于 `turn_models`、Token 算术逐条精确相等、`(arm, mutant_id)` 网格唯一无重复，并全量比对 `compute_summary(trials) == stored`。
2. **配对设计、多重比较与聚类说明**：四组均在同一批 150 个变异体上各运行 1 次（`4×150=600`），因此表中双侧 Fisher p 值未计入变异体配对与仓库/算子聚类结构，也未做多重比较校正，仅作探索性参考；Wilson 95% CI 仅刻画变异体抽样不确定性。
3. **`Hypothesis` 差分检查预算**：Gate-3 对 14 个未被任何模型击杀且被声称 `EQUIVALENT` 的变异体运行了每项 80 examples 的黑盒 `Hypothesis` 差分测试，未产生反例（`0` refuted）；这既可能反映部分真等价分支，也受限于黑盒随机输入难以穿透深层解析器语法状态，因此我们不声称这 14 个已数学证明等价。
4. **Token 统计口径（非美元成本）**：`total_tokens = input_tokens (2,157,521) + output_tokens (3,065,242) + cache_read_tokens (532,137)`，直接取自 `mcode exec` JSON 输出的 camelCase `usage` 字段，未按缓存读取折扣或模型单价折算实际金额。

---

## 快速复现与 CLI 使用

```bash
# 安装（开发模式，含 ruff）
pip install -e ".[dev]"

# 代码检查 + 全量单元测试（零网络、零外部依赖，CI 实测 Python 3.11 & 3.13）
ruff check src tests benchmark scripts
pytest -q -W error

# 校验已发布的 600 条实测数据（完整性 + 零回退 + 统计重算一致）
python benchmark/verify_results.py --expected-min 600

# 对任意 Python 文件生成保持行号的 AST 变异体
mutkill mutate path/to/file.py --repo demo --limit 20

# 对任意 pytest 测试文件执行静态 AST 反作弊门禁
mutkill check-test path/to/test_file.py

# 重新渲染双语离线 HTML 报告
mutkill report benchmark/results/results.json -o benchmark/results/report.html
```

---

## 致谢与署名

- 项目作者与维护：**March7th0**
- 架构设计、独立审核与验证：**Antigravity（Gemini Neon）**
- 基准执行引擎：**MiniMax Code**（`MiniMax-M3.1-Flash`、`MiniMax-M4` low/high effort）
- 靶库来源与许可：见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
- 本仓库代码许可证：[MIT License](LICENSE)

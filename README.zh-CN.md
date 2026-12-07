# tripverify

[English](README.md) | **简体中文**

**带有诚实判定空间的旅行行程约束检查。**

当检查器无法判断一条约束是否成立时，它就直说。它不会悄悄把答案向上凑成
*通过*，也不会向下凑成 *失败*。

[![CI](https://github.com/VelVet8418/tripverify/actions/workflows/ci.yml/badge.svg)](https://github.com/VelVet8418/tripverify/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tripverify.svg)](https://pypi.org/project/tripverify/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

---

## 30 秒上手

```bash
pip install tripverify
```

```python
from decimal import Decimal
from datetime import time
from tripverify.models import Plan, Activity, Money
from tripverify.constraints.base import verify_all

plan = Plan(
    days=1,
    budget=Money(amount=Decimal("300")),
    activities=[
        Activity(poi_name="Gulangyu Islet", day=1,
                 start=time(9, 0), end=time(12, 0),
                 cost=Money(amount=Decimal("35"))),
        Activity(poi_name="Nanputuo Temple", day=1,
                 start=time(11, 0), end=time(13, 0)),
    ],
)

for v in verify_all(plan):
    print(f"{v.state:<16} {v.constraint_id}")
```

```
NOT_APPLICABLE   budget_conformance
UNDECIDABLE      budget_total
SATISFIED        logical_consistency
UNDECIDABLE      opening_hours
VIOLATED         temporal_consistency
UNDECIDABLE      transit_feasibility
```

四种不同的答案，其中只有一个是「不」。

- **`VIOLATED`** —— 09:00–12:00 与 11:00–13:00 重叠。一个人不可能同时出现在两
  个地方。这是计划里真实存在的缺陷。
- **`UNDECIDABLE`**（预算）—— 寺庙没有标价。已知的 35 低于 300，所以总额
  *可能* 够，也可能不够。没人知道。
- **`UNDECIDABLE`**（营业时间、交通）—— 没有配置 `poi` 表，也没有路径规划
  provider，所以既没有营业窗口，也没有通行时间可比。
- **`NOT_APPLICABLE`**（`budget_conformance`）—— 这个检查比较的是花费与*题目*给
  出的上限，而这里没有传入上限。行程自己写的 `budget` 归 `budget_total` 管。

据我们所知，其他行程检查器在这三条 `UNDECIDABLE` 上都必须选 *通过* 或 *失败*。两种
选择都是错的，而且各自错在会污染你用它测出来的一切结果。

## 功能索引

| 能力 | 命令行 | Python 入口 | 模块 |
|---|---|---|---|
| 校验单个计划，输出各条判定与三种口径 | `tripverify verify PLAN.json` | `verify_all(plan, providers, constraints, expected)` | `tripverify.constraints.base` |
| 五状态判定与证据元组 | — | `VerdictState`、`Verdict`、`Evidence`、`Report` | `tripverify.verdict` |
| 三口径聚合、可判定率与错误率 | （`verify` 始终打印） | `aggregate(report)` | `tripverify.aggregate` |
| 单个检查器的故障隔离，落为 `ERROR` | — | `run_constraint(constraint, plan, providers)` | `tripverify.constraints.base` |
| 通过 entry point 发现约束（带缓存） | `--constraints a,b` | `registry()`、`default_constraints()`、`clear_registry_cache()` | `tripverify.constraints.base` |
| 输入格式转换，并列出无处安放的字段 | `--adapter auto\|canonical\|chinatravel\|travelplanner` | `ADAPTERS`、`get_adapter(name)`——只认外部格式；`auto` 与 `canonical` 由命令行解析，不是字典的键 | `tripverify.adapters` |
| 外部事实，以及通向 `UNDECIDABLE` 的唯一合法路径 | — | `Provider`、`ProviderValue`、`NoData` | `tripverify.providers` |
| 基于五个分量的规则集哈希 | `--fixture-id`、`--osm-extract`、`--osrm-params` | `ruleset_sha256(...)`、`HASH_FIELD_ORDER` | `tripverify.hashing` |
| 批量生成并写入可续跑的账本 | `tripverify run TASKS.jsonl --models M.json --ledger OUT.jsonl` | `run_batch(...)` | `tripverify.runner.driver` |
| 冻结的提示词协议与幂等键 | — | `SCAFFOLD_VERSION`、`render_prompt`、`cache_key` | `tripverify.runner.scaffold` |
| 最小修改量修复，无解时给出冲突核 | `tripverify repair PLAN.json` | `repair(plan, weights, max_seconds, seed)` | `tripverify.repair.solve` |
| 每种修改的代价 | `--weights W.json` | `EditWeights` | `tripverify.repair.weights` |

在 `tripverify.constraints` entry point 组中注册的约束：

| `constraint_id` | 判定什么 | 模块 |
|---|---|---|
| `budget_total` | 申报总花费对申报预算，并在价格不全时按下界作出判定 | `tripverify.constraints.budget` |
| `temporal_consistency` | 单个活动时间窗是否成立（含有上限的跨午夜），以及在行程相对分钟轴上是否两两重叠 | `tripverify.constraints.temporal` |
| `transit_feasibility` | 每段相邻行程的通行时间对计划留出的空闲时间，通行时间只来自 `routing` provider | `tripverify.constraints.transit` |
| `logical_consistency` | 同日两个活动声称占用完全相同的时间区间，即一人分身 | `tripverify.constraints.structural` |
| `required_poi` | 显式点名的 POI 是否字面出现；它需要 `names` 参数，因此无法由裸 entry point 实例化，必须由调用方传给 `verify_all` | `tripverify.constraints.structural` |
| `opening_hours` | 每次参观是否落在该 POI 公布的营业时间内，数据仅来自 `poi` provider；两侧均支持跨午夜；`00:00`–`00:00` 判为 `UNDECIDABLE`，因为「全天开放」与「营业时间未记录」是同样的六个字符 | `tripverify.constraints.hours` |
| `budget_conformance` | 总花费是否符合**题目**给出的上限；行程自己声明的 `budget` 字段一概不看 | `tripverify.constraints.budget` |

可选 extras 及各自引入的依赖：

| Extra | 安装 | 引入 | 用于 |
|---|---|---|---|
| `runner` | `pip install "tripverify[runner]"` | `httpx>=0.27` | `tripverify run`，即 `tripverify.runner` |
| `repair` | `pip install "tripverify[repair]"` | `ortools>=9.15` | `tripverify repair`，即 `tripverify.repair` |
| `dev` | `pip install "tripverify[dev]"` | `pytest`、`pytest-asyncio`、`hypothesis`、`mypy`，以及 `httpx` 与 `ortools` | 跑测试套件与类型检查 |

基础安装只依赖 `pydantic`。把 `httpx` 和 `ortools` 排除在外是刻意的：「判定内核
不调用任何语言模型，也不碰网络」是一条承重的论断，并且有测试在机械地强制它。

## 为什么这件事重要

把缺失数据当成 **通过** 的检查器，会奖励少说话。某个旅行基准的作者在自己的
打分器里发现了这一点，并把它写了下来：

> *"The dimension rewarded withholding information."*

他们量化了它：删掉 `arrival_time` 字段，让一个模型的分数从 0.447 升到了
**0.483**。隐瞒是有回报的。

把缺失数据当成 **失败** 的检查器则有反向的 bug：它让模型为测试框架自己的空缺
付账。这两种模式我们都在已发表的基准里见到过，方向正好相反。

解决办法不是换个更好的默认值，而是承认一个布尔量装不下「我不知道」。

## 五个状态

| 状态 | 含义 |
|---|---|
| `SATISFIED` | 证据表明约束成立 |
| `VIOLATED` | 证据表明约束被破坏 |
| `UNDECIDABLE` | 作出判断所需的数据缺失 |
| `NOT_APPLICABLE` | 该约束对这个计划不适用 |
| `ERROR` | 检查器自身出错 |

一条约束是怎么走到其中某一个状态的：

```mermaid
flowchart TD
    CHK["Constraint.check(plan, providers)"]
    CHK --> RAISE{"抛异常，或返回了<br/>非 Verdict 的东西？"}
    RAISE -->|是| ERR["ERROR"]
    RAISE -->|否| APPLY{"对这个计划<br/>适用吗？"}
    APPLY -->|否| NA["NOT_APPLICABLE"]
    APPLY -->|是| MAL{"数据写了，<br/>但格式有问题？"}
    MAL -->|是| ERR
    MAL -->|否| DATA{"需要的事实<br/>都有吗？"}
    DATA -->|否| BOUND{"部分证据已经<br/>足以定论？"}
    BOUND -->|是| VIO["VIOLATED"]
    BOUND -->|否| UND["UNDECIDABLE"]
    DATA -->|是| HOLD{"性质<br/>成立吗？"}
    HOLD -->|是| SAT["SATISFIED"]
    HOLD -->|否| VIO
```

图里有两个分支值得争论。

**「数据写了但格式有问题」是 `ERROR`，不是 `UNDECIDABLE`。** 预算写成 `NaN`，
或者费用用的币种与预算币种不一致，这些都不是「没人提供的事实」——计划把它们断
言出来了，只是无法比较。把这种情况塞进 `UNDECIDABLE`，scoped 口径会直接把它从
分母里扔掉。

**「部分证据已经足以定论」就是 `VIOLATED` 压过 `UNDECIDABLE` 的原因。** 费用非
负（负的费用破坏了这个前提，会被报为 `ERROR` 而不是绕过去推理），所以 *已知* 价格之和是真实总额的一个下界：一旦这个下界本身就超了上限，那么
给未标价的项目填任何价格都救不回预算。反方向的推断不成立——已知小计低于上限什
么也证明不了——所以那种情况留在 `UNDECIDABLE`，不被美化成 `SATISFIED`。

`ERROR` 与 `UNDECIDABLE` 的分开是刻意的。「这个博物馆在世界上就没有开放时间数
据」和「我的解析器崩了」是两类不同的问题，归属不同的人；把它们合在一起，就是把
bug 藏进一个看起来像数据缺口的状态里。

**`UNDECIDABLE` 绝不被静默折叠。** 聚合分数永远三种口径一起报，因为选哪一个会
改变答案：

```
strict            0.6667   (UNDECIDABLE counts as failure)
lenient           1.0000   (UNDECIDABLE counts as pass)
scoped            1.0000   (UNDECIDABLE excluded from denominator)
```

如果一个排行榜只报一个数字却不说用的是哪种口径，那这个数字跟任何东西都不可比。

### 两种粒度

上面三种口径每个约束只算一次判定，于是分不出「15 个景点里 1 个闭馆后才去」和
「15 个里 8 个闭馆后才去」：两者都是一个 `VIOLATED`。所以报告同时按*活动*计数：

```
element level (one judgement per activity, activity-scope constraints only):
  counts            14 satisfied, 1 violated, 0 undecidable
  strict            0.9333
```

只有逐活动判定的约束能这样计数，并且每个约束在类上自己声明：`opening_hours`、
`logical_consistency`、`temporal_consistency`、`transit_feasibility` 为
`scope = "activity"`；两个预算约束与 `required_poi` 为 `scope = "plan"`——它们没有
逐活动的通过与不通过。活动粒度的判定在 `evidence.element_states` 里列出每个被判定
活动各自的状态；若这些状态折叠后与判定本身不一致，内核直接把它改判为 `ERROR`。
**计数来自检查器自己的声明，而不是汇总结果的人去猜。**

单位始终是活动。三个相互重叠的活动计 3，而不是 3 个重叠对；一段时间不够的交通
同时标记它两端的活动。无法逐活动计数的判定列在 `not counted` 里，不会从分母中悄悄
消失。

**比较两份行程时用计数，不要用比率。** 元素级比率的分母是行程自己选择的活动数，
于是多加四个没问题的活动就能稀释掉一个真实错误：三份各违反恰好一处营业时间的行程，
得分 0.9778 / 0.9804 / 0.9825，顺序完全由行程长短决定。比率回答的是「*这一份*
行程有多大比例站得住」——对单份行程是公允的问题，跨行程比较则是被操纵的。
`satisfied` / `violated` / `undecidable` 三个计数与比率并列报告，正是为此。

## 流水线

```mermaid
flowchart TD
    IN["plan.json<br/>canonical / ChinaTravel / TravelPlanner"]
    IN --> AD["tripverify.adapters<br/>嗅探格式，列出未能映射的字段"]
    AD --> PLAN["tripverify.models.Plan"]
    PLAN --> VA["constraints.base.verify_all<br/>每个检查器一次 run_constraint"]
    REG["entry points<br/>tripverify.constraints"] --> VA
    PROV["tripverify.providers<br/>NoData 是通向 UNDECIDABLE 的唯一路径"] --> VA
    VA --> V["verdict.Verdict 列表<br/>状态 + Evidence"]
    V --> REP["verdict.Report<br/>semantics_version、ruleset_sha256"]
    REP --> AGG["aggregate.aggregate"]
    AGG --> S["strict<br/>UNDECIDABLE 算失败"]
    AGG --> L["lenient<br/>UNDECIDABLE 算通过"]
    AGG --> C["scoped<br/>UNDECIDABLE 不入分母"]
```

`NOT_APPLICABLE` 永远不进任何分母；`ERROR` 既不进任何通过率的分子，也不进它的
分母——它单独以 `error_rate` 的形式呈现，并以 1% 为阈值把住 `run_valid`。分母为
空时，比率是 `NaN` 而不是 `0.0`：把「什么都没能判定」报成「全都失败了」，正是
这个库存在的目的所要避免的缺陷。

## 命令行

```bash
tripverify verify plan.json
tripverify verify plan.json --format json --constraints budget_total,temporal_consistency
```

格式自动识别；ChinaTravel 与 TravelPlanner 的计划在入口处被转换，任何在规范模型
里没有归宿的字段都会被列出来，而不是无声丢掉。

退出码：`0` 干净，`1` 有东西被违反，`2` 本次运行自身不可信（`ERROR` 太多），
`64` 用法错误。

## 批量跑

生成计划与判定计划是两件事，这个切分是刻意的：判定内核绝不能获得网络依赖，所以
调用模型的那一半放在一个 extra 后面。

```bash
pip install "tripverify[runner]"
tripverify run tasks.jsonl --models models.json --ledger out.jsonl -k 3
```

runner 存在的理由是：一次基准运行是几天里几万次调用，而它出错的两种方式都是无
声的：

- **跑到一半崩掉。** 每次生成都以
  `(scaffold_version, task_id, model_id, prompt_hash, k_index)` 为键，追加写入
  一个 JSONL 账本。重跑同一条命令即续跑；账本最后一行若被崩溃截成一半，只丢这
  一行，别的都不丢。
- **网关替你失败。** 结果状态是 `OK` / `PARSE_FAIL` / `REFUSED` /
  `TRANSPORT_FAIL`，而最后一个 **不** 被当成已完成。503 是测试框架的失败，不是
  模型的：把它算成完成，会让这一项从实验里掉出去，而分母还在数它。归因到模型的
  各项比率把它排除在外；另有一个 `transport_fail_rate` 单独报告本次运行自身的
  健康度。

一次生成怎么落到这四个状态之一，以及每个状态算在哪里：

```mermaid
flowchart TD
    REQ["一次生成<br/>(task, model, k)"]
    REQ --> T{"网关给出了<br/>可用的回答？"}
    T -->|否| TF["TRANSPORT_FAIL"]
    T -->|是| P{"能抽出一个<br/>JSON 计划对象？"}
    P -->|是| OK["OK"]
    P -->|否| R{"读起来<br/>像拒答？"}
    R -->|是| RF["REFUSED"]
    R -->|否| PF["PARSE_FAIL"]
    OK --> DEN["COUNTED_IN_DENOMINATOR<br/>只有 OK，别无其他"]
    OK --> MA["MODEL_ATTRIBUTABLE<br/>OK、PARSE_FAIL、REFUSED"]
    PF --> MA
    RF --> MA
    TF --> HLT["transport_fail_rate<br/>分母是全部记录；<br/>续跑时重试"]
```

先尝试抽取、再判断拒答，这个顺序是刻意的：一个有效的计划，其文本恰好包含
"I cannot visit the temple on Monday" 这样的话，它仍然是 `OK`；先匹配拒答措辞
会把它误判。

`COUNTED_IN_DENOMINATOR` 里只有 `OK`，所以一个连计划都没吐出来的模型，绝不会被
当成一个违反了约束的计划来打分。`MODEL_ATTRIBUTABLE` 是另外三个，不含
`TRANSPORT_FAIL`，这正是把测试框架自身的毛病挡在 `parse_fail_rate` 和
`refusal_rate` 之外的东西。账本是只追加的，所以一次先撞上 503、在下次续跑中成
功的生成会留下两条记录；规则是 `TRANSPORT_FAIL` 可以被任何记录取代，其余状态永
不被取代。

提示词协议以 `scaffold-v1` 冻结——单轮、无工具、强制 JSON、temperature 0.7、一次
解析重试、8192 输出 token、关闭扩展思考——并随包发布。其中任何一项改动都作为
`scaffold-v2` 发布并重跑，因为在悄悄改过的协议下产生的分数，与它之前的分数不
可比。

## 修一个计划

知道计划坏了，不如知道让它变好所需的最小改动。这一层也在它自己的 extra 后面，
理由和 runner 一样：判定内核不能获得一个求解器。

```bash
pip install "tripverify[repair]"
tripverify repair plan.json
```

```
result: 1 edit, total cost 60 (proven minimal: no cheaper repair exists under these weights)

edits:
  SHIFT_TIME     Nanputuo Temple [#1]  10:00 -> 11:00   cost 60
```

```mermaid
flowchart TD
    PL["Plan"] --> BLD["repair.model.build<br/>requirements 与 keeps，<br/>各自挂在一个 assumption literal 上"]
    PL --> EXC["repair.edits.Exclusion<br/>start / end / cost 未知者：<br/>不入模型，单独报出"]
    W["repair.weights.EditWeights<br/>挪时间 1/分钟、换天 120、删点 240、<br/>15 分钟网格"] --> BLD
    BLD --> SLV["repair.solve.repair<br/>CP-SAT，只假定 requirements，<br/>keeps 自由"]
    SLV --> F{"可行？"}
    F -->|是| MCS["最小权重纠正集<br/>SHIFT_TIME / CHANGE_DAY / DROP_ACTIVITY"]
    MCS --> RES["RepairResult.repaired_plan<br/>仅当 status 为 OPTIMAL 时 proven_minimal"]
    F -->|否| CORE["repair.core.extract_conflict<br/>冲突核，按删除法收缩"]
    RES --> RT["由命令本身守住的往返校验：<br/>打印之前先对修复后计划跑 verify_all，<br/>被建模的约束上出现 VIOLATED 即退出 3"]
    CORE --> RT2["同一个校验的另一个方向：<br/>对原始计划跑 verify_all，<br/>被建模的约束上没有 VIOLATED 即退出 3"]
```

修复就是一个 **最小权重纠正集**。硬约束是计划的可行性要求；软约束说的是「保持
旅行者原本写的样子」；你不得不打破的那个最便宜的软约束集合，*就是* 最小改动。
一次求解给出修复；而当不存在任何修复时，同一套机制会指出哪些要求无法同时成立：

```
$ tripverify repair impossible.json
result: INFEASIBLE -- no set of edits satisfies every requirement. A conflict
core is printed instead of a repair.

conflict core (1 item): this cannot be met by any set of edits.
  Proven minimal: every item below is necessary. Changing any one of them
  removes the conflict.
  Requirements they cannot all meet (1):
    - The total cost must stay within the budget of -6.02 CNY
exit code: 1
```

求解器从不读取判定结果：`repair.model` 把 `temporal_consistency` 和
`budget_total` 重述为 CP-SAT 表达式，于是每条规则都有两份互相独立的陈述。无论命
令给出的是哪一种答案，它都会先用 `verify_all` 校验这个答案再打印出来，所以这份
独立性是在 *你这份* 计划上被检验的，而不只是在往返测试想得到的那些计划上：

```
re-verification (the kernel, run again on the repaired plan):
  [SATISFIED]       temporal_consistency     modelled by the solver
  [NOT_APPLICABLE]  budget_total             modelled by the solver
  [UNDECIDABLE]     opening_hours            not modelled -- the repair made no claim about it
```

两个方向都要校验，因为两者都是断言：

- **「这是修复后的计划」**——交回来的这份计划上，被求解器建模的约束都不能仍然
  是 `VIOLATED`。
- **「没有任何改动集能修好这份计划」**——在 *原始* 计划上，至少要有一条被建模的
  约束是 `VIOLATED`。否则命令就要打印冲突核并以 `1` 退出，也就是在记录上留下一
  条针对你行程的判定，而检查器并不为它背书。

两个方向都只认 `VIOLATED`。`UNDECIDABLE` 只是如实报出，绝不被惩罚：
`opening_hours` 与 `transit_feasibility` 在这条路径上没有 provider，若因此判定失
败，等于让 strict 口径成了这个命令默认的隐含约定。`ERROR` 同样不算——它的意思是
判定根本算不出来，这比「这里是错的」要弱；而这个区分并非吹毛求疵，它正是本项目
真实出现过的那次分歧：一笔负成本让内核在预算上给出 `ERROR`，而求解器却说这份计
划无法修复，于是用户会被告知「你的预算要求无法满足」，而检查器的回答其实是「我
根本无法判定这份预算」。

校验不通过时退出码为 `3`，并在输出里明说：缺陷在 tripverify，不在你的计划。检查
器才是规范——往返校验失败时，改的是 CP-SAT 那一侧。

退出码：`0` 修复完成且已证明最小，或本就干净；`1` 不可行，于是打印冲突核而不是
修复；`2` 本次运行什么都没证明——修复未被证明最小，或在时限内什么也没判定出来；
`3` 内核不为这个答案背书（两个方向都算）；`64` 用法错误；`70` 修复模型自身的内
部错误。

它不会做三件事：

- **编造它不知道的东西。** 没有开始时间的活动无法被放上时间轴，价格未知则总额
  无从得知。这些都会报在一个你不可能错过的区块里，结果也明确地不对它们作任何断
  言。它们是这一层的 `UNDECIDABLE`。
- **把猜测称作最小。** 只有求解器证明了最优性时，`proven_minimal` 才为真。在超
  时之前找到的修复是一个管用的修复，不是最小的那个，而它会如实说明。
- **重新规划。** 它挪时间、换日期、删停留点。它从不改名、也不新增——换成另一个
  POI 是一份新行程，不是对你这份的修复。

我们 **不** 声称修复比重新规划更省力；Nebel 和 Koehler 已经证明，保守的计划修改
与规划同样困难，某些情形下更难。支持它的理由是 *计划稳定性*（Fox 等，
ICAPS-06）：你要的是改动最少的那份自己的行程，而不是一份最优行程。

开始时间默认量化到 15 分钟。这是测出来的，不是假定的：在一个 20 个活动的计划
上，分钟级网格耗时 6550 ms，15 分钟网格 286 ms，**达到的最优值完全相同**。而权
重（挪时间 1/分钟、换天 120、删点 240）不是测出来的——它们是对人类偏好的一个猜
测，命令行会如实标注这一点，而你发表的任何结果都应说明是哪组权重产生的。

## 设计准则

- **判定内核不调用任何语言模型，也不碰网络。** 同一个计划、同一个规则集版本，
  判定永远相同。一个你无法复现的校验器不算校验器。
- **每条判定都带着它的证据**：涉及哪些活动、来自哪些数据源、每个数据源说了什
  么、以及为什么由此得出这个结论。两个数据源不一致时，两个值都报出来，不偏向任
  何一方。
- **缺失数据只有一条合法路径** 进入判定：某个 provider 返回 `NoData`。抛异常的
  provider 是 bug，并且会被当作 bug 报出来。
- **可复现性由五个分量一起哈希**，其中包含 OSM 数据切片与 OSRM 构建参数。把它们
  漏掉，两台机器就可能在同一个哈希下产生不同的通行时间。

## 现状

早期阶段。已实现并测试：判定语义、约束内核、格式适配器、verify 命令行、批量
runner，以及修复层。尚未完成：厦门开放时间 fixture、路径规划 provider，以及
MCP server。

`opening_hours` 之所以存在，是因为我们自己被它坑过：十二份模型生成的厦门行程
全部校验通过，其中三份把上岛安排在了当天最后一班渡轮之后。输出里没有任何地方
提示过「开放时间从未被看过」。所谓的 12/12，真实准确率是 9/12。

它现在是一个已注册的约束，但有一条同样需要明说的前提：**它需要一个 `poi`
provider 才能说出任何东西。** 没有配置 provider 时，它对每次参观都报
`UNDECIDABLE`——这是诚实的，但不是一次检查。给它一张 POI 表（以 `poi` 为键传入
`TableProvider.from_jsonl(...)`），它才会作出判定。能提供这张表的厦门 fixture
仍未完成。

欢迎提 issue 和 PR——尤其欢迎关于判定边界该划在哪里的分歧。那些才是有意思的
bug。

## 许可证

Apache-2.0

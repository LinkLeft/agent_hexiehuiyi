# 独立 LangGraph 投研 Agent 项目

建立日期：2026-11-15。

## 从零开始运行（新电脑）

以下步骤已在全新 clone 的目录中逐条实测（Windows）。命令都在仓库根目录执行，以 Windows PowerShell 为例；macOS 的写法见第 0 步的对照表。本节之后的内容是开发记录，其中链接的 md 文档和 `outputs/` 目录没有纳入版本库，在仓库中打不开属正常。

用 Codex 等编程助手时，可以直接让它"按 README 把项目跑起来"：仓库根目录的 `AGENTS.md` 写明了首次搭建的步骤、开始前需要向你确认的事项和常见问题。

### 0. 环境要求

- 系统：Windows 10/11（x64），或 Apple Silicon Mac（M1–M4，macOS 14 及以上）。**Intel Mac 不支持**：torch、onnxruntime 等固定版本没有 Intel Mac 安装包。
- Python 3.12 及以上。Mac 可用 `brew install python@3.12` 或 python.org 的安装包。
- 能访问 PyPI 与 huggingface.co。国内网络可先设置 `HF_ENDPOINT=https://hf-mirror.com`，第 2 步下载后仍按官方哈希校验。
- 磁盘：虚拟环境约 2 GB（含 torch），模型约 1.3 GB。
- 只有旧的 PDF→HTML 转换流程（`convert`）需要浏览器：优先用本机的 Microsoft Edge；没有 Edge 时（如 Mac）先运行一次 `python -m playwright install chromium`。

下文命令以 Windows PowerShell 为例，macOS 按下表替换：

| 项目 | Windows PowerShell | macOS（zsh / bash） |
|---|---|---|
| 项目里的 Python | `.\.venv\Scripts\python.exe` | `.venv/bin/python` |
| 路径分隔符 | `outputs\batch1` | `outputs/batch1` |
| 设置环境变量 | `$env:HF_ENDPOINT = "..."` | `export HF_ENDPOINT="..."` |
| 复制文件 | `Copy-Item a b` | `cp a b` |
| 离线 demo 脚本 | `.\run-demo.ps1` | `./run-demo.sh` |

Mac 与 Windows 的两处差异：Mac 上 opencv 固定为 5.0.0.93（5.1 的 Mac 安装包要求 macOS 15）；Docling 在两边都固定用 CPU 运行，保证入库结果一致（可用环境变量 `KNOWLEDGE_DOCLING_DEVICE` 改为 `mps` 等）。

### 1. 建环境、装依赖

```powershell
git clone https://github.com/LinkLeft/agent_hexiehuiyi.git
cd agent_hexiehuiyi
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-knowledge-lock.txt
.\.venv\Scripts\python.exe -m research_agent.knowledge doctor   # 五项都应为 true
.\.venv\Scripts\python.exe -m unittest discover -s tests        # 应全部通过；1 项因缺本地实验脚本而跳过
```

macOS：

```bash
git clone https://github.com/LinkLeft/agent_hexiehuiyi.git
cd agent_hexiehuiyi
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install -r requirements-knowledge-lock.txt
.venv/bin/python -m research_agent.knowledge doctor
.venv/bin/python -m unittest discover -s tests
```

第一个依赖文件只够运行离线 demo 和资料获取；入库压缩与 RAG 需要第二个（docling、torch 等）。

### 2. 下载模型

```powershell
.\.venv\Scripts\python.exe -m research_agent.knowledge fetch-models --with-retrieval
```

- 两个 Docling 模型（约 385 MB）下载到 `data/models/docling/`，入库压缩时自动使用。
- `--with-retrieval` 另下载向量模型 multilingual-e5-small 与重排模型 mmarco-mMiniLMv2（约 941 MB）到 `data/models/`；只做关键词检索可以不加。
- 版本固定为实验所用的提交，逐文件校验 SHA-256，不使用符号链接。不要跳过这一步让程序首次运行时自动下载：在未开启开发者模式的 Windows 上，HuggingFace 自动下载会因无法创建符号链接而失败（WinError 1314）。
- 中断后重新执行即可，已校验通过的文件不会重复下载。

### 3. 离线 demo（验证编排，不需要模型）

```powershell
.\.venv\Scripts\python.exe -m research_agent demo
```

### 4. 准备 PDF 与清单（manifest）

**方式 A：自备 PDF。** 写一个清单文件，例如 `manifest.json`：

```json
{
  "date": "2026-12-05",
  "downloads": [
    {"path": "D:/reports/example.pdf", "name": "example.pdf", "source": "local",
     "source_date": "2026-11-12", "published_at": "2026-11-12"}
  ]
}
```

| 字段 | 说明 |
|---|---|
| `path` | 必填。PDF 的绝对路径，或相对仓库根目录的路径 |
| `name` | 显示名 |
| `source` | 来源名称 |
| `source_date` / `published_at` | 可选。来源帖子时间 / 报告发布日期 |
| `sha256` | 可选。填写后会校验文件内容 |
| 顶层 `date` | 可选。入库日期 |

**方式 B：从原投研系统获取。** 需要原系统 MCP 的访问地址（含 key）和两颗星球的群组 ID：

```powershell
$env:VISIONE_MCP_URL = "<原系统提供的 MCP HTTPS 地址>"
Copy-Item source_groups.example.json source_groups.local.json   # 再把其中的群组 ID 改成真实值
.\.venv\Scripts\python.exe -m research_agent fetch --query "NVIDIA" --source "180K Research" --max-items 2 --max-files 2
```

PDF 保存在 `data/files/`。运行生成的 `outputs/<run_id>/state.json` 可直接作为第 5 步的清单。

### 5. 入库压缩（PDF → 证据包）

```powershell
.\.venv\Scripts\python.exe -m research_agent.knowledge build manifest.json outputs\batch1 --as-of 2026-12-05
```

- 默认用 Docling 解析（需要第 2 步的模型）；加 `--parser native` 则不使用模型，速度更快。
- **摩根士丹利模板的第 1 页右栏默认不保留**：以第 1 页 x≈374pt 的竖线为界，右栏只保留分析师的姓名、邮箱、电话，其余内容（职位、问卷邀请、评级、目标价、盈利预测表、右栏图表等）不分块、不进索引。丢弃的范围和数量记在清单的 `layout_exclusions` 中，整页图片读取时同一区域会被遮盖。只对同时有这条竖线和 morganstanley.com 联系人的第 1 页生效；加 `--keep-sidebar` 可保留右栏。
- **每份报告开头会加一个"核心观点块"**，由对话中的 GPT 撰写（见下方"核心观点任务"）。入库会先停在"等待核心观点"（`waiting_for_summary`），导入结果并 `resume` 后进入"等待审查"（`needs_review`）。加 `--no-summary` 可跳过。
- 每份 PDF 的证据包在 `outputs\batch1\documents\<文档ID>\candidate\`，体积汇总在 `outputs\batch1\report.json`。最后停在"等待审查"属正常，审查入口见 `knowledge review`。
- 中断后执行 `knowledge resume outputs\batch1` 继续。
- 查看证据包内容：`knowledge read <candidate 目录>`（核心观点块排在最前）或 `--blocks <块ID>`；把图表块渲染成图片：`knowledge figure <candidate 目录> <块ID>`。

#### 核心观点任务

**用 Codex 等能执行命令的编程助手时，不需要手动操作**：对它说"把 outputs\batch1 里待写核心观点的报告处理掉"即可。仓库根目录的 `AGENTS.md` 写明了完整步骤和质量要求，助手会自动读取并依次完成"列出任务 → 阅读报告 → 撰写 → 导入 → 继续运行"。只用 ChatGPT 网页版或聊天窗口时，才需要按下面的命令手动操作。

```powershell
# 列出等待撰写核心观点的报告：输出任务文件路径、task_sha256 和结果模板
.\.venv\Scripts\python.exe -m research_agent.knowledge summary-tasks outputs\batch1
# 把任务文件交给对话中的 GPT，把结果填进模板保存为 summary.json，然后导入并继续
.\.venv\Scripts\python.exe -m research_agent.knowledge summary-import outputs\batch1\documents\<文档ID> summary.json
.\.venv\Scripts\python.exe -m research_agent.knowledge resume outputs\batch1
```

任务文件里有报告全部正文块（含块编号）、撰写要求（`instructions`）和结果格式（`contract`）。结果外层格式与第 7 步相同，`result` 示例：

```json
{"core_views": [{"text": "最新进展对中国光模块公司偏正面，且多数担忧自 8 月以来已反映在股价中。",
                 "source_block_ids": ["p0001-d0007", "p0001-d0009"]}],
 "argument_logic": [{"text": "短期内难以找到或新建替代产能，美国供应商也可能在美国境外建厂。", "source_block_ids": ["p0001-d0009"]}],
 "key_evidence": [{"text": "11 月 11 日中际旭创、天孚通信、光迅科技等重估 10–17%。", "type": "data",
                   "quote": "saw a 10-17% re-rating on November 11", "source_block_ids": ["p0001-d0008"]},
                  {"text": "11 月 10 日路透报道，微软游说暂缓禁止进口中国产光模块。", "type": "event",
                   "source_block_ids": ["p0001-d0007"]}]}
```

（示例取自"大摩-中国光模块"报告，在 Docling 解析的证据包上校验通过。块编号随解析方式和批次变化，实际撰写时以任务文件中的 `blocks` 为准。）

- 三部分依次是：核心观点（1–5 条）、核心论证思路（1–8 条，按推理顺序）、关键论据（1–15 条，`type` 为 `data` / `event` / `other`）。每条不超过 800 字。
- 每条都必须在 `source_block_ids` 里写出依据的原文块，块编号必须存在。`data` 类论据必须附 `quote`，且须能在所引的原文块里逐字找到；只有所引的块全是没有原生文字的图表时才可省略。
- 核心观点块是 GPT 写的导读，**不是原文证据**：它不带页码，不能被绑定为引用，也不进入检索索引；问答时仍须引用原文块。

### 6. 建索引并检索

```powershell
.\.venv\Scripts\python.exe -m research_agent.rag index outputs\index.sqlite3 outputs\batch1\documents\<文档ID>\candidate --experimental --grounded-regions --model-cache data\models
.\.venv\Scripts\python.exe -m research_agent.rag search outputs\index.sqlite3 "Sangfor cloud business growth drivers" --mode hybrid --typed-delivery --model-cache data\models
```

- 可以一次传入多个 candidate 目录。索引路径必须是新文件，重建时换一个文件名。
- `--experimental`：未经人工审查的证据包必须加这个参数才能建索引，这是有意设置的验收关口。
- `--grounded-regions`：为封面表（按行还原"字段 + 数值 + 列标题"）和组合图另建检索入口，命中后仍返回原表、原图。注意：摩根士丹利模板第 1 页右栏的评级、目标价表默认已在第 5 步丢弃；若需要检索这类数据，入库时加 `--keep-sidebar`。
- `--typed-delivery`：交付证据时按图表和正文分流，与最近一轮评测的配置一致。
- 研报多为英文，直接检索时用英文关键词效果更好；问答流程中由 GPT 在 plan 阶段改写查询。
- 不需要向量时，建索引加 `--lexical-only`，检索用默认的 `--mode lexical`，都不需要模型。

### 7. 问答（GPT 对话协作）

系统不调用生成式模型 API。需要 GPT 判断的四个阶段——plan（规划）、assess（判断证据是否充分）、answer（作答）、review（独立复核）——会暂停并导出任务文件。把任务交给对话中的 GPT 完成，按下面的格式写成结果文件，导入后继续运行。

```powershell
# 启动；运行目录必须是新目录
.\.venv\Scripts\python.exe -m research_agent.rag start outputs\runs\q1 outputs\index.sqlite3 "深信服云业务高增长的驱动因素有哪些？" --mode hybrid --typed-delivery --model-cache data\models
# 查看当前任务：输出任务文件路径、task_sha256 和结果模板
.\.venv\Scripts\python.exe -m research_agent.rag pending outputs\runs\q1
# 把 GPT 的结果填进模板，保存为 response.json，然后导入并继续
.\.venv\Scripts\python.exe -m research_agent.rag import outputs\runs\q1 response.json
.\.venv\Scripts\python.exe -m research_agent.rag resume outputs\runs\q1
```

- 重复 `pending → import → resume`，直到状态不再是 `waiting_for_GPT`。顺序为 plan → assess（证据不足时最多补查 2 轮）→ answer → review（不通过时最多修订 2 次）。
- 最终状态 `completed_model_review` 表示通过了模型复核，**不等于人工验收**。
- `start` 另有两个可选参数：`--first-pass-planning`（首轮查询拆分指导）、`--evidence-completion`（比较题按报告补齐证据）。

#### GPT 结果文件格式

每个阶段的结果文件外层格式相同。`rag pending` 输出的 `response_template` 已经填好 `task_id`、`task_sha256` 和 `actor`，只需填写 `context_id` 和 `result`：

```json
{
  "task_id": "<当前任务 ID>",
  "task_sha256": "<rag pending 输出的 task_sha256>",
  "actor": "GPT_dialogue",
  "context_id": "<本次 GPT 对话的标识，任意非空字符串>",
  "result": {}
}
```

- 任务文件的 `payload` 里有本阶段需要的全部材料：`contract` 写明本阶段的要求，answer 阶段另有 `reader_instructions`。
- 任务、索引或证据包在导入前被改动过，结果会被拒收；同一任务不能导入两份不同的结果。
- review 阶段的 `context_id` 必须与 answer 阶段不同，即由另一个对话独立复核。

各阶段 `result` 的最小示例：

**plan（规划）**

```json
{"task_type": "explanation",
 "subquestions": [{"id": "drivers", "query": "Sangfor cloud business growth drivers", "filters": {},
                   "required": ["云业务增长的驱动因素"], "quota": 2}],
 "explanation": "单一报告的观点解释"}
```

`task_type` 为 `fact` / `explanation` / `comparison` / `change` / `abstention`；1–4 个子查询，`quota` 合计不超过 8；子查询可选 `evidence_type`（`visual` 或 `text`）；`filters` 可用 `document_ids`、`entities`、`sources`、`kinds`、`published_from`、`published_to` 等。

**assess（判断证据是否充分）**

```json
{"sufficient": true,
 "requirements": [{"subquestion_id": "drivers", "requirement": "云业务增长的驱动因素", "status": "supported",
                   "evidence_ids": ["<文档ID>:<块ID>"], "explanation": "该块列出了三个驱动因素"}]}
```

每条 `required` 恰好判定一次，`status` 为 `supported` / `missing` / `conflicting`。`evidence_ids` 只能取自任务 `payload.available_evidence_ids`。若 `sufficient` 为 false 且补查未满 2 轮，必须附 `followup_plan`（格式同 plan）。

**answer（作答）**：先用工具把要引用的原文绑定到证据块，取输出中的 `matches[0]` 作为一条 binding：

```powershell
.\.venv\Scripts\python.exe -m research_agent.knowledge bind-quote <candidate 目录> "<原文中的一句话>" --blocks <块ID>
```

```json
{"disposition": "answered",
 "answer_draft": "<初稿>",
 "answer": "<最终回答全文>",
 "missing": [],
 "claims": [{"text": "<回答中原样出现的一句话>", "kind": "source_fact", "bindings": ["<bind-quote 输出的 matches[0]>"]}],
 "evidence_checks": {
   "qualifiers": [],
   "inferences": [],
   "formula_consistency": {"applicable": false, "status": "not_applicable", "source_refs": [], "explanation": "无公式"},
   "unit_check": {"status": "not_applicable", "source_refs": [], "explanation": "不涉及数值单位"},
   "self_check_completed": true}}
```

- `disposition`：`answered` / `partial` / `abstained`。证据不足时不能用 `answered`；`partial` 和 `abstained` 必须在 `missing` 中列出缺失内容。
- 每条 claim 的 `text` 必须原样出现在 `answer` 中。`kind` 为 `source_fact` / `author_view` / `inference`；`inference` 需要写 `limitation`，且限定语也要出现在 `answer` 中。
- binding 引用的证据必须是本次交付给读者的（见任务 `payload.reference_packages`）。原文中的 may、could 等限定词要在 `qualifiers` 中逐条对应。
- 涉及计算时，用 `rag calculate` 由程序重算，结果写入 `calculations`。

**review（独立复核）**

```json
{"verdict": "pass", "issues": [],
 "checks": {"numbers": true, "entities_periods_units": true, "qualifiers": true, "source_conflicts": true,
            "citation_support": true, "vision_used_when_required": true, "gaps_disclosed": true}}
```

7 项检查全部为 true 且 `issues` 为空时才能给 `pass`；否则给 `needs_revision`，流程退回 answer 阶段修订。

### 常见问题

- **跳过第 2 步、由程序自动下载模型时报 401 或 WinError 1314**：401 是本机存有已过期的 HuggingFace 登录令牌（删除 `%USERPROFILE%\.cache\huggingface\token` 或重新登录）；1314 是无权创建符号链接。两种情况都执行第 2 步即可解决。
- **`rag index` 报 `Candidate packages require explicit experimental mode`**：加 `--experimental`，见第 6 步。
- **`fetch` 报"未配置来源群组 ID"**：见第 4 步方式 B。
- **Mac 上安装依赖时开始从源码编译 opencv 或 torch，或提示找不到版本**：通常是 Intel Mac 或 macOS 低于 14，这两种情况不受支持。
- **把 Windows 上生成的数据拷到另一台电脑**：证据包目录（`candidate/`）只用相对路径，可以直接拷贝；但入库批次目录和索引文件里记录的是原电脑的绝对路径，拷过去不能直接用，要用拷过去的证据包重新建索引。
- **入库停在 `waiting_for_summary`**：这是在等核心观点，见第 5 步"核心观点任务"；不需要时入库加 `--no-summary`。

---

以下为开发记录。

**最新 v20：检索按需解压（2026-11-25）**：命中文档后只加载命中页与必要关联页；一次查询内复用解压结果，前 20 个召回只展开前 8 个证据。14 份报告的 37 条关键词查询，前后完整返回内容一致；累计解压页数 **3,722 → 278（减少 92.53%）**，平均耗时 **769.7 → 365.2 ms**，P95 **1,607.4 → 726.2 ms**。新索引取消逐查询全包内容哈希，保留实时权限／版本检查、文件变动检测与实际读取对象的 SHA-256 校验；旧索引保留原校验，重建后才启用新方式。完整测试 102 项通过，最终专项另覆盖 1 项新增混合检索测试。文档包未变化，索引增加 253,952 B，未回收云端原件。见[详细报告](检索按需解压优化_2026-11-25.md)与[逐查询实测](outputs/lazy-retrieval-20261125-v20/benchmark.json)。实验关键词索引为 `outputs/lazy-retrieval-20261125-v20/after.sqlite3`；这些是本机预热测量，不代表完整 RAG 准确率或生产性能验收。

**最新 v19：自动图组与引用绑定修复（2026-11-25）**：已知失败样例回归达到研究图组 **9/9**、扫描文字组 **2/2**；237 个区域在 3 个 DPI 下共 711 次像素对照一致。52 条限定语摘录完成工具绑定（37 条原生文字、15 条独立视觉复核），修正旧 9 处块号错配。新 4 份包为 **8,540,735 B，节省 16.5929%**，比 v18 增加 15,809 B 的归属／上下文元数据；14 份合计候选节省 **15.4280%**。完整测试 95 项通过。见[详细报告](自动图组与引用绑定修复_2026-11-25.md)、[总览与引用对照](outputs/group-routing-20261125-v19/comparison.html)、[最终图组并排对照](outputs/group-routing-20261125-v19/group-comparison-r3/index.html)。新 4 份选用 `outputs/group-routing-20261125-v19/packages-r3/`；旧 10 份仍用 v18。没有重跑 24 题盲答，未完成所有引用字段迁移或全页语义验收；原件保留，云端回收 0。

**最新 v18：新样本泛化与无损重压缩（2026-11-25）**：新增 180K Research／2030FY 各 2 份报告，共 70 页。旧 10 份无损重压缩后为 **17,072,794 B，节省 14.8330%**；新 4 份为 **8,524,926 B，节省 16.7473%**。14 份原始结构内容、解压资源与读取接口结果均保持一致。6 道限定语定向回归经过一次程序反馈自修复后严格通过；新 24 题正文严格 24/24，但自检引用追溯仅 17/24，9 个研究图表组严格分组仅 2/9。答案正确不等于图组和引用均合格；未全量上线、未回收原件。见[详细报告](新样本泛化与无损重压缩_2026-11-25.md)、[新题逐题对照](outputs/generalization-20261125-v18/comparison.html)、[自动图组原件对照](outputs/generalization-20261125-v18/group-comparison/index.html)。新资源位于 `outputs/generalization-20261125-v18/repacked-v2/`，旧版本保留；下一步修自动归属和精确引用绑定，本轮未推进 RAG 验收或语义删减。

**上一轮 v17：12 处图组修复及独立读者复测（2026-11-25）**：53 个标题／来源读取入口实测返回唯一正确图组，全部 7,090 块原文与底层图形资源保留。两侧各重答 120 题，核心答案均 120/120，严格忠实性原件 119/120、候选 118/120，关键错误均为 0。当轮候选包 **17,265,431 B**，比原 PDF 减少 **13.8720%**。见[当轮修复与复测报告](图组修复与独立读者复测_2026-11-25.md)和[12 处修复前后及 120 题对照](outputs/paired-diagnostic-20261125-v17/comparison.html)。v18 的定向测试不改写此处历史 120 题成绩；原件保留，最终人工验收留在正式替换前。

**上一轮 v16 独立读者诊断**：两侧各 120 题，严格模型判分原件 120/120、候选 117/120（1 处原文尺度矛盾遗漏，2 处轻度可能性弱化）；表格／图表 60 题均答对。当时确认的 12 个图组裁剪／标题归属缺陷已在 v17 修复。历史[诊断报告](独立读者对照诊断_2026-11-25.md)和[双侧答案及图像对照](outputs/paired-diagnostic-20261125-v16/comparison.html)保留，不能当作当前版本。

**2026-11-25 执行顺序更新**：用户明确要求先做独立读者对照测试，不等待人工复核；人工验收留到正式替换云端原件前。新增 `benchmark_materials prepare ... --split all --diagnostic` 可为未人工冻结的题集生成诊断材料，结果不自动发布文件。两侧使用独立上下文，候选侧先读结构化块／图表组，整页回退单独计数。历史[人工审核交接](人工来源复核交接_2026-11-24.md)仍供最终验收使用，不再阻塞诊断测试。

**最新独立来源预审**：不继承本对话的子 Agent 预审 120 题，发现并复查修正两项金标准问题，当前 120/120 获得模型来源预审批准；这不是盲测或人工验收。查看[修正后的来源题审核页](outputs/independent-pre-review-v16/source-review-corrected.html)与[预审记录](独立模型来源预审_2026-11-24.md)。原始草稿保留用于追溯，正式材料应基于修正后的题集经人工确认再冻结。文档包未改变，实际回收仍为 0。

**历史真实报告候选 v16**：10 份、196 页，20,046,251 B → 17,250,486 B（减少 13.9466%）。当时修正 China Equity 首页图标及两张图表之间的标题／来源误关联，五个实际读取入口均找到正确所有者；当轮全量回归 70 项通过，最终专项回归 4 项通过。见[当轮记录](首页图表归属修正验证_2026-11-24.md)及[修正前后对照](outputs/ai-docling-20261124-v16/context-review/index.html)。最新候选及问答诊断以本文顶部 v17 为准；全量语义标注与逐份人工验收仍未完成。

**历史 v16 完整复核入口**：[10 份报告逐块对照](outputs/ai-docling-20261124-v16/review/index.html)，覆盖 196 页、7,090 块及 1,202 个视觉区域（包含标识和未分类区域）。已检查 6,573 个本地链接，附各文档的空白验收模板；导出不会批准文件。见[复核步骤与完成条件](完整复核入口与完成条件_2026-11-24.md)。该页面没有包含本次 v17 修复，当前修复与测试见顶部 v17 对照页。

历史 v15 为 17,249,414 B，完成 14 个标题／来源组修正，见[当轮记录](图表标题与来源补全验证_2026-11-24.md)和[对照](outputs/ai-docling-20261124-v15/context-review/index.html)。其中记录的首页图标待修项已在 v16 关闭。

历史 v13 为 17,247,913 B，完成前 13 个图表／表格组修正和 125 个关联读取入口检查，见[当轮记录](真实报告图表组修正与读取验证_2026-11-24.md)。中间 v14 的 3 张标题扩框问题已在 v15 修正，不作为最新推荐候选。

验收入口现已要求完整 80 道冻结题的双侧实际作答与人工逐题评判，并验证材料和候选包哈希；手填汇总分数无法发布。65 项工程测试通过，10 个真实候选均拒绝仅交汇总分数的验收请求。见[逐题验收证据与发布门槛](逐题验收证据与发布门槛_2026-11-24.md)。这次只加强验收代码，未将真实报告标为已通过。

2026-11-24 已跑通无文字层的合成扫描页 Docling／OCR，补齐表格单位与图表远距离脚注，并验证原页回退；单独样本最终减少 8.73%，不计入真实 10 份报告收益。见 [扫描页与图表组回退验证](扫描页与图表组回退验证_2026-11-24.md)及[修正前后对照](outputs/scan-fixture-20261124/comparison.html)。56 项工程测试通过，仍未代替独立语义验收。

历史记录：2026-11-24 最初整理了 [120 题来源答案草稿](评测集来源标注进展_2026-11-24.md)，按 40 调试／80 验收划分。旧审核页面保留原始答案；最新来源预审及两题修正见本文顶部，正式问答准确率仍未测得。

现已为 90 题定位候选证据，并备好 40 道调试题的原件／文档包成对材料，见 [证据映射与独立读者材料](证据映射与独立读者材料_2026-11-24.md)。候选映射仍待确认，独立作答尚未运行。

历史候选 v11：20,046,251 B → 17,245,228 B（减少 13.9728%），修复 GREATER 跨页表格关联。见[跨页修复记录](跨页表格证据修复_2026-11-24.md)、[跨页对照](outputs/ai-docling-20261124-v11/cross-page-review/index.html)。此前完整页机械检查见[v10 记录](完整页保真与压缩验证_2026-11-24.md)及[完整页对照](outputs/ai-docling-20261124-v10/page-review/index.html)。这些是历史版本记录，最新以 v13 为准。

本目录是新编排项目，与同级 `pdf-lab/` 完全分开。包括离线编排演示、原投研系统 MCP 的搜索/读取/下载子图，以及独立 PDF → HTML 转换流程。模型识别目前通过人工结果导入协作，未连接 GPT API。

这次安装的是供应用使用的 LangGraph 库，不是克隆官方框架仓库。后续修改本项目的节点、状态和工具适配器即可，通常不需要改 LangGraph 框架源码。

## 目录与隔离

```text
和谐汇一_yiman_agent/
├── pdf-lab/                     原 PDF 工作台，保留原代码、依赖与数据
└── research-agent-langgraph/    本次建立的新项目
    ├── .venv/                  新项目独立 Python 环境
    ├── research_agent/
    │   ├── state.py            研究状态、证据结构
    │   ├── graph.py            节点、条件分支、检索循环
    │   ├── ports.py            数据源与分析器扩展接口
    │   ├── demo.py             明确标注的离线样例
    │   ├── retrieval_graph.py  真实搜索、读取、下载三个节点
    │   ├── mcp_source.py       官方 MCP 客户端与鉴权配置读取
    │   ├── file_store.py       文件校验及独立存储
    │   ├── live.py             真实检索运行与记录
    │   └── __main__.py         命令行入口
    ├── tests/                  编排行为检查
    ├── data/                   本项目 SQLite 检查点，运行后生成
    ├── outputs/                本项目输出，运行后生成
    ├── requirements.lock.txt   已安装依赖的精确版本
    └── run-demo.ps1            离线启动入口
```

不引用 `pdf-lab` 的 Python 模块，不读取它的数据库，不复用它的虚拟环境。真实 MCP 连接在运行时读取本机已有配置，不复制密钥到项目。下载文件保存在新项目自己的 `data/files/`。当前命令行入口关闭 LangSmith 跟踪上传，无需 LangSmith 账号。

## 离线分析编排示例

```mermaid
flowchart TD
    S[开始] --> P[plan：研究计划]
    P --> R[retrieve：检索与阅读]
    R --> A[assess：检查证据缺口]
    A -->|仍有缺口且未达轮数上限| F[refine：调整查询]
    F --> R
    A -->|证据满足或达到上限| O[report：输出结果及缺口]
    O --> E[结束]
```

图由真实的 `StateGraph` 编译和执行，节点间共享 `ResearchState`。SQLite 检查点保存每次运行的状态，使用 UUID 区分研究任务。默认最多检索 2 轮，可设置 1–5 轮；到达上限仍缺证据时，状态标记为 `insufficient_evidence`。

当前 `DemoSource` 提供虚构且明确标注的样例，`DemoAnalyst` 用规则驱动分支。它验证编排结构，不生成真实投研结论，也不代表已经实现大模型自主决策。检查点不等于跨任务长期记忆；当前未实现长期记忆、自动清理或向量检索。

## 在 Windows 上运行

在本目录打开 PowerShell，无需激活环境：

```powershell
.\.venv\Scripts\python.exe -m research_agent demo
```

也可运行：

```powershell
.\run-demo.ps1 -Question '验证行业研究的补充检索流程'
```

结果写到 `outputs/<thread_id>/report.md` 和 `state.json`。这些结果都是离线演示记录。

输出编排图：

```powershell
.\.venv\Scripts\python.exe -m research_agent graph
```

关闭进程后读取之前的状态，将占位值替换为运行返回的 ID：

```powershell
.\.venv\Scripts\python.exe -m research_agent show <thread_id>
```

验证安装和编排行为：

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

在另一台机器重建独立环境（Python 3.12 以上，当前验证版本为 3.12.7）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

直接在项目目录使用 `python -m research_agent`，不需要把项目安装到全局 Python。

## 后续如何接入真实能力

### 1. 数据来源：MCP 适配器

已用三个独立节点实现，详见下方“真实 MCP 检索”。`graph.py` 与 `ports.py` 中的合并检索接口仅供旧的离线演示使用。新的真实子图采用异步 MCP 客户端、异步节点与 `ainvoke`，后续可以整体挂到研究主图中，也可以扩展单个节点。

### 2. 分析决策：模型适配器

实现 `ResearchAnalyst` 的计划、缺口检查、查询改写和报告生成方法。配置选定模型服务和凭据后，用真实分析器替换 `DemoAnalyst`。模型返回应通过结构化校验，报告中的事实应引用已检索证据；资料正文不能作为工具调用授权。需要根据实际模型调用增加超时、预算、重试和错误状态。

### 3. 文件处理：独立工具适配

旧 PDF 工作台保持不变。新的转换节点位于 `research_agent/conversion/`，具备分块、文本与图表处理、评估、人工结果导入和检查点恢复能力；扫描文字识别仍需人工协助。

### 4. 更复杂的工作流

专题研究、证据冲突检查和跨任务记忆仍可后续扩展。PDF 转换已提供暂停恢复、静态对照验收页和人工验收记录；没有网页编辑器。

原 MCP 目前提供读取能力，本项目不具备云端文件替换、删除或存储回收能力。

## 真实 MCP 检索

```mermaid
flowchart LR
    S[开始] --> A[search：source_search]
    A --> B[read：source_get]
    B -->|有可下载 PDF 且下载开启| C[download：source_file]
    B -->|无 PDF 或只读模式| D[finish：汇总记录]
    C --> D
    D --> E[结束]
```

三个业务节点独立，便于将来给搜索增加排序、给读取增加证据抽取、给下载增加缓存或重试。`finish` 只汇总运行状态，不调用模型。整个子图可作为未来投研主图的资料获取模块；当前尚无大模型自主选材或投资结论生成。

### 连接与运行

配置优先级：环境变量 `VISIONE_MCP_URL`，其次读取 `$CODEX_HOME/config.toml`（未设置时使用 `~/.codex/config.toml`）中的 `mcp_servers.visione-source.url`。原配置保持不变，凭据不会进入图状态、日志或结果文件。没有使用浏览器/Kimi 代替 MCP。

两颗星球的群组 ID 不写在源码里：先读环境变量 `VISIONE_SOURCE_GROUPS`（JSON，如 `{"180K Research": "<ID>", "2030FY": "<ID>"}`），否则读项目根目录的 `source_groups.local.json`（已被 git 忽略，格式见 `source_groups.example.json`）。未配置 ID 的来源会在发起任何 MCP 调用前被拒绝。

使用官方 MCP Python SDK 的 Streamable HTTP 客户端，执行初始化、工具发现和工具调用。当前固定 SDK 1.30.0（1.x 兼容线路）。

```powershell
# 只检查连接和工具，不读取资料
.\.venv\Scripts\python.exe -m research_agent mcp-check

# 搜索、读取、下载；来源可选 both / "180K Research" / "2030FY"
.\.venv\Scripts\python.exe -m research_agent fetch --query 'NVIDIA' --source '180K Research' --max-items 1 --max-files 1

# 只搜索和读正文，不下载附件
.\.venv\Scripts\python.exe -m research_agent fetch --query '机器人' --source '2030FY' --max-items 3 --max-files 0

# 读取检索状态与显示真实编排图
.\.venv\Scripts\python.exe -m research_agent live-show <run_id>
.\.venv\Scripts\python.exe -m research_agent graph --live
```

默认检索一页（每页 20 条）、最多读取 2 条、最多尝试下载 2 个 PDF。`--max-pages` 可设 1–10，`--max-items` 1–20，`--max-files` 0–20。这是每次运行的资源预算，不是知识库的累计下载额度。来源筛选在本地执行，所以远端总匹配数不等于选定星球的条数。当前只接入用户指定的两颗星球，不请求收费智库或专家原文。

搜索先按来源名过滤；读取后再核对群组 ID。只下载 `downloadable=true` 的 PDF，不下载图片或绕过权限。工具调用间隔至少 3.2 秒，未自动重试权限或额度错误。

### 保存与校验

- `outputs/<run_id>/documents/<item_id>.json`：来源、帖子时间、摘要、授权正文和附件清单。摘要与正文分开，`original_granted` 标记授权结果。
- `data/files/<sha256>.pdf`：内容寻址存储，相同文件内容不会重复保存。当前重复运行仍会请求 MCP 文件，下载完成后再去重。
- `outputs/<run_id>/state.json`、`report.md`：运行清单、文件路径、大小、页数、SHA-256 与未完成项。
- `outputs/<run_id>/connection.json`、`tool_calls.json`：无密钥的服务能力及调用记录。
- `data/retrieval.sqlite3`：真实检索的独立检查点；PDF 二进制与完整正文不写入检查点。搜索摘要会保存，用于追溯候选资料。

下载首先处理 MCP 内嵌附件；若工具明确返回 REST 下载地址，则只允许访问同源 HTTPS 地址，不自动跟随跨域跳转或自行拼接下载 API。未知返回格式会明确报错。单文件上限 128 MiB。

PDF 必须通过来源大小匹配、`%PDF-` 文件头、`%%EOF` 结束标记、严格解析及页面内容流读取，之后原子落盘。无法解析、大小不符或需要密码的文件不作为成功产物发布。这些检查用于发现传输或文件结构异常，不能证明上游 PDF 内容没有缺页或金融观点准确。

无结果为 `no_results`；全部读取失败为 `failed`；部分读取/下载失败为 `partial`。没有 PDF 时下载状态为 `no_pdf_attachments`，不会虚报下载成功。真实验收结果见 `MCP_VALIDATION.md`。

## PDF 转 HTML

完整操作、节点、状态、输入结果格式和限制见 [转换指南](docs/pdf-html-conversion.md)。

```powershell
.venv/Scripts/python.exe -m research_agent convert start --manifest outputs/recent-20261115-3c78936e/completed-manifest.json
.venv/Scripts/python.exe -m research_agent convert pending --batch outputs/conversion-60e34839a36303fa
.venv/Scripts/python.exe -m research_agent convert resume --batch outputs/conversion-60e34839a36303fa
```

每份文件生成独立阅读包、来源映射、浏览器截图和逐页对照页面。原件保留，云端回收为 0；完成转换不等于人工验收或压缩收益成立。

## AI 文档包与 Docling 压缩实验

后续 v6 阅读文本修复见 [重复绘制文字修复](重复绘制文字修复_2026-11-24.md)：94 个块中的 590 个重复绘制片段合并为可逆阅读文本，图形资源沿用 v5，正式语义验收仍待完成。

新流程使用 `research_agent.knowledge`，与旧 HTML 转换分开。运行方式及质量门槛见 [AI 知识库实现与验收说明](AI知识库实现与验收说明.md)；本机结果见 [Docling 分块与文件压缩实测](Docling分块与文件压缩实测_2026-11-24.md)。

```powershell
.venv/Scripts/python.exe -m research_agent.knowledge resume outputs/ai-docling-20261124-v5
.venv/Scripts/python.exe -m research_agent.knowledge.audit outputs/ai-docling-20261124-v5
.venv/Scripts/python.exe -m research_agent.knowledge.comparison outputs/ai-docling-20261124-v5
```

离线对照入口：`outputs/ai-docling-20261124-v5/review/index.html`。候选通过自动核对也仍需图表语义和问答验收；原件保留，实际云端回收为 0。

## 官方资料

- [LangGraph 概览和安装](https://docs.langchain.com/oss/python/langgraph/overview)
- [状态持久化说明](https://docs.langchain.com/oss/python/langgraph/persistence)
- [官方 PyPI 包](https://pypi.org/project/langgraph/)

安装版本与验证结果见 `VALIDATION.md`。

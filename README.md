# 课题组论文管理与智能问答系统

> 面向课题组的知识库问答系统 —— 基于 RAG（检索增强生成）的论文管理与智能问答
> 论文 PDF 解析、章节级切片、混合检索、引证溯源、离线评测与阈值标定

本系统把课题组积累的论文 PDF 加工成**可检索、可溯源、可问答**的结构化知识库，
并用 RAG 约束大模型的回答：**只答文献库里有依据的问题，引用必须能追溯到具体论文段落，
不确定就明确说"未检索到相关文献"，绝不编造论文、作者、DOI 或实验结论。**

## 一、这套系统解决什么问题

课题组做文献调研、写综述、复现论文时，通用大模型会给出两种坏答案：
**凭空编造不存在的论文/引用**（学术不端级风险）和**泛泛而谈、不落到具体论文**（没有用）。

本系统把"问答"约束成三件事：

1. **忠于文献**：回答必须基于检索到的论文条目，用 `[1][2]` 标注引用来源；
2. **可溯源**：引用能回溯到具体论文的**某个章节段落**（章节摘要 + 原文引用片段），而非整篇 PDF；
3. **敢拒答**：检索置信度不足时明确说"未检索到相关文献"，而不是用勉强沾边的条目硬凑。

边界说明：用户**主动上传/粘贴**的论文段落、自己的写作草稿属于"用户提供的材料"，
可以、也应当就材料本身做分析（讲了什么、方法是否成立、与哪些文献相关），
不受"文献库未收录"限制——只有"回答文献库之外的标准结论"时才受拒答约束。

## 二、架构

```
┌──────────────┐   REST + SSE    ┌──────────────────────────────────────────┐
│  Streamlit   │ ──────────────► │  API 层 (FastAPI)                        │
│  前端(瘦客户端)│ ◄────────────── │  auth / chat / knowledge / papers ...    │
└──────────────┘                 └───────────────┬──────────────────────────┘
                                                 │
                    ┌────────────────────────────▼─────────────────────────┐
                    │ 服务层（编排，不含 SQL / 不含 HTTP）                  │
                    │ ChatService · IndexService · PapersService           │
                    └───────┬──────────────────────────────┬───────────────┘
                            │                              │
              ┌─────────────▼────────────┐   ┌─────────────▼──────────────┐
              │ 检索层                   │   │ 仓储层（SQLAlchemy 2.0）    │
              │ BM25 → 向量 → RRF → 重排 │   │ users/sessions/messages/... │
              │ → 三档相关性截断          │   └─────────────┬──────────────┘
              └─────────────┬────────────┘                 │
                            │                              │
              ┌─────────────▼────────────┐   ┌─────────────▼──────────────┐
              │ ChromaDB + docstore      │   │ SQLite (WAL)                │
              └──────────────────────────┘   └────────────────────────────┘
```

设计要点：

| 决策 | 理由 | 代价 |
|---|---|---|
| 前后端分离（Streamlit 只做 API 客户端） | 服务可独立部署/测试，接口可被其他工具复用 | 多一个进程 |
| 检索分四段（召回→融合→重排→截断） | 每段可单独消融，指标可归因 | 调参维度变多 |
| 论文按**章节切片**（一篇论文 = 多个 chunk） | 检索粒度到"章节"，能精确召回"方法"而非整篇 | 需处理切片塌缩 |
| 只存**章节摘要 + 原文引用片段**，不落全文 | 版权边界 + 不泄露未发表全文 + 检索内容可控 | 无法直接引用长段落原文 |
| 阈值由 `calibrate` 分位数标定 | 换模型/换语料规模后绝对值阈值必然失效 | 换模型/换量级要重标 |
| 无 API Key 时降级为抽取式作答 | 任何环境可演示、可自动化测试 | 回答质量下降 |

## 三、目录

```
paper-rag/
├─ src/acm_coach/
│  ├─ config.py            # pydantic-settings，唯一配置出口
│  ├─ core/                # logging(结构化) / security(JWT+PBKDF2) / errors / metrics
│  ├─ db/                  # models / session(WAL+迁移) / repositories
│  ├─ rag/                 # text / bm25 / vector / rerank / query / packer / index
│  ├─ services/            # chat / knowledge / index / intent / llm
│  ├─ papers/              # parser(PDF解析) / extractor(元数据) / builder(章节切片+溯源)
│  ├─ evaluation/          # metrics(唯一口径) / runner(消融) / paper_runner(论文消融)
│  │                       #   / paper_citation(引证保真度) / calibrate(标定)
│  ├─ api/                 # app / deps / schemas / routers/*
│  └─ cli.py               # init-db / ingest-papers / index / eval-papers / calibrate / serve
├─ frontend/app.py         # Streamlit 瘦客户端
├─ data/                   # papers(PDF) + chroma + index + labels + reports
├─ scripts/                # 冒烟、报告、清理
├─ tests/                  # 单元 + 接口测试
└─ docs/                   # 01~05 方法基线(检索/安全/加工方法论) + 06 论文解析与元数据抽取
```

### 论文处理流水线（papers/ 模块）

```
PDF 目录 ──scan──► 解析(MinerU→unstructured→pypdf 三级降级)
   │                    │
   │                    ▼
   │              元数据抽取(标题/作者/年份/DOI/摘要，规则优先+LLM兜底)
   │                    │
   │                    ▼
   │              章节切片(每章一个 chunk，id=PAPER-<key>#<idx>)
   │                    │
   │                    ▼
   │              章节摘要 + 原文引用片段 合成 → knowledge_items 表(source="paper")
   │                    │
   └────────────────────┴──► index（BM25 + 向量）──► 可检索可问答
```

- **只存摘要不存全文**：`content` 只放每章的规则式摘要（头部若干句）+ 短引用（≤200 字），
  全文仅在解析阶段的 `raw/papers/<sha1>.json` 快照与内存中，不落库。
- **三级解析后端降级**：MinerU（版面/公式/表格还原最好）→ unstructured（版面分区）→
  pypdf（纯文本兜底，必装）。缺哪个后端就自动跳到下一级，任何环境都能跑。
- **元数据三级抽取**：PDF 自带 metadata → 规则（DOI 正则 + 首页启发式）→ LLM 兜底
  （只喂首页 3000 字，不喂全文，避免未发表全文送进第三方大模型）。缺失字段记空、标来源，
  **不猜测、不编造**。

## 四、快速开始

```bash
# 1) 依赖（建议虚拟环境）
python -m venv venv && venv\Scripts\activate      # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
# 可选：论文解析增强后端（不装也能跑，用 pypdf 兜底）
pip install -r requirements-papers.txt

# 2) 配置
copy .env.example .env      # 留空 DEEPSEEK_API_KEY 也能跑（降级模式）

# 2.5) 预下载重排模型（g4 真实 cross-encoder 必需，约 1.1 GB）
# Windows 国内网络建议走镜像；下载一次后自动缓存在 ~/.cache/huggingface
set HF_ENDPOINT=https://hf-mirror.com
venv\Scripts\python.exe -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-base')"
# 不下载也能跑，但重排会降级为融合打分（见已知限制）

# 3) 建库 + 放入论文 PDF + 解析入库 + 建索引
python -m acm_coach.cli init-db
mkdir data\papers            # 把 *.pdf 放进去（或用 PAPERS_DIR 指向已有目录）
python -m acm_coach.cli ingest-papers --dry-run    # 先试跑，看解析/抽取效果
python -m acm_coach.cli ingest-papers              # 正式入库
python -m acm_coach.cli index --max-vectors 1500   # 重建 BM25 + 向量索引

# 4) 启动
python -m acm_coach.cli serve          # http://127.0.0.1:8000/docs
streamlit run frontend/app.py          # http://localhost:8501（另开窗口）
```

> **启动快慢**：`serve` 后约 1s 即可登录（`/healthz` 立即可用），索引与模型在后台
> 线程预热（约 12s）；`/readyz` 会等到索引真正就绪才返回 200。首个检索请求若在预热
> 完成前到达，会在锁上等待，不会拿到空索引。`WARMUP_RERANKER=false` 可让重排模型改为
> 首次对话再加载（省约 1.2GB 常驻内存）。

> **首次登录**：管理员口令见 `.env` 的 `ADMIN_PASSWORD`；未配置时启动日志会打印
> **一次性随机口令**。不提供任何默认口令（`admin123` 之类）。

### 部署到服务器（课题组内网 / 云主机）

```bash
# 1) 宿主预下载模型（Dockerfile 设了 HF_HUB_OFFLINE=1，容器内不会联网下）
HF_ENDPOINT=https://hf-mirror.com python3 -c \
  "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-base')"

# 2) 启动（docker-compose 已把宿主 ~/.cache/huggingface 只读挂进容器）
cp .env.example .env && vim .env      # APP_ENV=prod, LOG_JSON=true, 强随机 ADMIN_PASSWORD
docker compose up -d --build

# 3) 首次初始化（在 api 容器内）
docker compose exec api python -m acm_coach.cli init-db
docker compose exec api python -m acm_coach.cli ingest-papers
docker compose exec api python -m acm_coach.cli index --max-vectors 1500
```

上线检查清单：

- 安全组只放 22 / 80 / 443；8000（API）与 8501（前端）用 Nginx 反代，不要裸端口对公网。
- `ENABLE_DEBUG_API` 保持 `false`——调试路由是整条不注册，开了会暴露检索参数。
- `DEEPSEEK_API_KEY` 走环境变量注入，`.env` 已在 `.gitignore`，**切勿提交或贴进日志**。
- **论文全文绝不发送给第三方大模型**：元数据抽取只喂首页 3000 字；问答只喂章节摘要，
  未发表稿件/审稿意见等敏感内容需在入库前按 `sensitivity` 分级把关。
- 启动后确认日志出现 `重排模型加载成功：`；否则 g4 会静默降级为融合打分。
- readiness 探针用 `/readyz`（等索引就绪）而非 `/healthz`（只证明进程活着）。
- 建索引是**增量续跑**语义；删论文后向量是快照，需按已知限制重建。

## 五、语料与数据

| 来源 | 内容 | 可信度 |
|---|---|---|
| 论文 PDF（`data/papers/`） | 章节摘要 + 原文引用片段 + 元数据（标题/作者/年份/DOI/摘要） | 可作引用依据 |
| 精读笔记（`data/curated/` 可选） | 课题组自撰的方法论笔记、复现记录 | 可作结论依据（高可信） |

- **论文按章节切片**：一篇论文切为多个 chunk，每块只含该章摘要 + 短引用（≤约 500 字）。
- 入库报告：`data/reports/paper_ingest_report.json`。

**版权边界**：只存**章节摘要 + 原文引用片段**，**不存论文全文**；解析出的全文只短暂
存在 `raw/` 快照与内存，不落库。元数据（标题/作者/DOI）来自 PDF 自带 metadata 或规则
抽取，属于书目级信息。

**溯源契约（`knowledge_items.meta_json`）**：论文条目记录
`doi / authors / year / sha1 / pdf_path / backend / license`，便于权利人主张删除时
定位"该停哪个文件、哪个解析通道"。全文未入库，因此不构成对论文全文的复制传播。

## 六、检索与评测

```bash
# 论文检索评测（消融 g1–g5 + 语义查询 + 引证保真度）
python -m acm_coach.cli eval-papers --verify

# 引证保真度评测（需人工标注集）
cp data/labels/paper_qrels.template.json data/labels/paper_qrels.json
# … 人工填写 query / gold_chunk_id / gold_support_span …
python -m acm_coach.cli eval-papers-citation

# 阈值标定（换模型/换语料规模后必须重跑）
python -m acm_coach.cli calibrate --sample 120
```

- **消融分组**：`g1` BM25 / `g2` 向量 / `g3` 混合 / `g4` 混合+重排 / `g5` 混合+融合打分
  （对照真实 cross-encoder 的净收益）
- **指标**：Hit@1/3/5/10、MRR@10、NDCG@10、Recall@100、P50/P95 延迟、空结果率、
  引证保真度（`citation_fidelity`）
- **相关性定义**：目标 chunk = rel 2；同主题/同引用论文 = rel 1（规则化标注，可复算）
- **语义查询构造**：合成查询刻意剔除标题/DOI 等词法锚点（逼检索走语义而非词法），
  并保留一组含精确标题的对照组，用于对照复现"含题名查询上重排无益、语义查询上重排
  才有价值"的教训
- **引证保真度**：分两层——retrieval 层（回答 `[n]` 引用的 chunk 是否真的在召回结果里）
  与 ground-truth 层（回答结论能否在目标 chunk 原文找到支撑句，需人工标注）
- 阈值标定输出 `data/reports/calibration.json`，含"库规模+模型+度量"指纹
- `--verify` 护栏：论文 chunk 数为 0 或重排截断长度不足时报警，防静默失效

## 七、安全基线

| 项 | 实现 |
|---|---|
| 口令 | PBKDF2-HMAC-SHA256，600k 次迭代，16 字节随机盐；哈希串自带迭代次数 |
| 会话 | JWT HS256，claims 仅 `sub/role/ver/iat/nbf/exp/jti/iss`；`token_version` 支持改密即失效 |
| 越权 | 所有 `/{id}` 查询的 SQL 同时带 `user_id`；越权返回 404 而非 403（防枚举） |
| 爆破 | 同账号连续 5 次失败锁定 5 分钟 |
| 审计 | `audit_logs` append-only（SQLite 触发器拒绝 UPDATE/DELETE）；越权访问统一落审计 |
| 合规 | `knowledge_items` 具备 status/visibility/sensitivity/retention_days/meta_json；检索入口 fail-closed |
| 密钥 | 无硬编码；`.env` 不入库；`data/.secret` 自动生成 JWT 密钥 |
| 行为日志脱敏 | `retrieval_logs.query` 只存 `sha256 前 16 位 + 长度` 指纹，不落查询原文 |
| 论文全文保护 | 全文不落库、不送第三方 LLM；元数据抽取只喂首页 3000 字 |
| PIPL | 导出：`GET /api/v1/export/my-data`；删除权：`DELETE /api/v1/me` 按依赖清除本人数据 |

## 八、已知限制（如实说明）

1. **章节切分是启发式**：按"数字编号 / 常见章节名"正则切分，双栏版面、无标题的 PDF
   会退化为按空行切段，摘要质量下降（MinerU 可缓解）。
2. **重排模型需预下载才生效**：`bge-reranker-base` 未缓存时自动降级为融合打分
   （`0.55 语义 + 0.30 词面 + 0.15 词法`）。启动日志出现 `重排模型加载成功` 才是真重排。
3. **删除不是即时生效**：向量是快照，删除论文后需重建索引。
4. **陈旧 chunk 残留**：论文重新解析后章节数变化，旧 chunk 不会自动删除，需 purge + 重建。
5. **元数据抽取非 100% 准确**：规则覆盖常见出版社格式，冷门格式需 LLM 兜底；无 Key 且
   规则失败时标题退回文件名，需人工核对。
6. **未做引用关系抽取**：只抽元数据与章节摘要，未抽取参考文献列表/引文网络（属后续扩展）。
7. **单机部署形态**：登录限流与缓存是进程内实现，多实例需换 Redis。
8. **论文条目暂未做检索加权**：`type_boost` 当前只对 `curated`（精读笔记）加权，论文
   chunk 以默认权重参与检索；如需论文笔记优先召回，需加 `source=="paper"` 分支并重新标定。

## 九、常用命令

```bash
python -m acm_coach.cli ingest-papers --dry-run   # 试跑：只看解析/抽取统计，不写库
python -m acm_coach.cli ingest-papers --no-llm    # 禁用 LLM 元数据兜底（纯规则，离线可跑）
python -m acm_coach.cli ingest-papers --limit 50 --offset 100  # 分批续跑
python -m acm_coach.cli index --max-vectors 1500  # 重建/增量补建索引
python -m acm_coach.cli eval-papers --verify      # 论文消融评测
python -m acm_coach.cli eval-papers-citation      # 引证保真度评测
python -m acm_coach.cli calibrate --sample 120    # 阈值标定
python -m acm_coach.cli stats                     # 语料与运行态统计
pytest -q                                         # 跑测试
```

## 十、方法基底说明

本系统的检索（BM25+向量+RRF+重排）、评测（消融+指标唯一口径+阈值标定）、安全
（JWT+RBAC+审计+溯源契约）等底层方法论，源自一套企业级 RAG 系统的工程实践。`docs/01~05`
保留其方法基线（检索调优、知识加工、安全合规等，原文以竞赛场景举例，方法论可复用），
`docs/06`《论文 PDF 解析与元数据抽取》说明迁移到论文场景的改动。代码包名仍沿用
`acm_coach`（历史遗留，改名需连带重构全部 import 与测试，暂未处理）。

# `lexical_trainer` — 词法分类器离线权重表训练工具

位于 `tools/lexical_trainer/`，专为 `rena` 词法分类器（[DESIGN.md](../../classifier_backend/include/rena/classifier_backend/lexical/DESIGN.md)）批量训练稀疏 log-odds 权重表。

核心架构：**C++ 可插拔特征抽取器（零偏差复用 `rena-core` 与 `rena-classifier-backend`） + Python 训练/校准/评估/导出管线（`pipenv` 独立环境，不耦合 C++ 语义后端）**。

**此工具完全由 AI 生成（Gemini 4 Neon），请谨慎使用。**

---

## 1. 消费描述分类场景：语料如何获取

消费描述（账单流水、商户备注、刷卡记录）属于**超短、多语言混排、品牌/商户名高度密集**的文本，公开通用新闻语料匹配度不高，建议按以下 4 个来源组合构建：

1. **公开金融/账单/商户分类数据集**：
   - 英文公开账单/交易分类集：Kaggle / HuggingFace 上的银行交易分类数据集（如 `Bank Transaction Categorization`、`Personal Finance / Expense Classification`、MCC 商户类别码映射语料），以及公开的 Yelp / Google Places 商业类目商户名称。
   - 中文商户/生活服务词表：美团/大众点评类目体系、高德/百度地图 POI 分类名录、国家标准 MCC 商户类别描述、常见连锁品牌列表（餐饮、商超、航司、医院、药房等）。
2. **自有账单脱敏数据（最贴近真实分布）**：
   - 从微信账单、支付宝账单、银行信用卡 CSV 中导出历史交易记录；
   - 仅保留商户名 + 商品/交易摘要字段，剥离姓名、卡号、订单号、精确手机号与地址；
   - 将高置信规则/人工核对过的一批历史流水作为黄金验证/测试集（`val` / `test`）。
3. **Python 生态大模型 / 脚本合成与泛化扩增（纯 Python 离线完成）**：
   - 基于目标类别的 `description` + `prompt`，通过 Python 生态调用外部 LLM API 或本地推理脚本，按多种真实流水模板批量生成带噪变异样本：
     - 前缀/渠道噪声：`美团-`、`支付宝-`、`财付通-`、`POS消费 `、`STRIPE *`
     - 大小写与全角混排：`STARBUCKS`、`ＳＴＡＲＢＵＣＫＳ`、`KFC 宅急送`
     - 分店括号与截断：`星巴克(国贸店)`、`滴滴快车*北京`
4. **必须专门采集“噪声 / 非消费 / 无法词法判别”样本（OOD Noise）**：
   - 如 `扫二维码付款`、`微信转账`、`微信红包`、`信用卡还款`、`零钱提现`、`余额宝转入`、`POS机刷卡消费`、`商户退款` 等；
   - 这些样本标为空标签（`labels: []`），专门用于压低通用交易词（如 `付款`、`扣款`、`订单`、`消费`）的误触发，逼迫词法层对无明确商户证据的流水**弃权**，交由后续语义层处理。

---

## 2. 语料分组策略（`train` / `val` / `test` / `noise`）

1. **4 类分组职责**：
   - `train`（约 70%）：用于候选词挖掘（LLR/卡方）、一轮 L1 稀疏拟合、二轮精确重拟合（Refit）。
   - `val`（约 15%）：用于超参调优、自动偏置校准（`prior_calibrated` / `precision_targeted` / Platt Scaling / Softmax 温度缩放）以及搜索推荐的级联短路阈值 $(\tau_{\text{accept}}, \delta)$。
   - `test`（约 15%）：完全隔离的最终评估集，检验真实泛化精度、短路覆盖率与噪声误接收率。
   - `noise`（全负标签样本，`labels: []`）：建议占总语料的 **10%~25%**，并**按比例混入 `train`、`val`、`test` 三个 split 中**：
     - 混入 `train`：在拟合时充当背景负例，抑制泛化停用词获得正权重；
     - 混入 `val`：保证 `precision_targeted` 校准能真实惩罚高误报词；
     - 混入 `test`：测量 `noise_zero_hit_abstain_rate` 和 `noise_false_accept_rate`。
2. **关键防泄漏规则：按商户/主体 `group` 切分**：
   - 同一个连锁商户的多条变形流水（如 `星巴克 美式` 和 `STARBUCKS 拿铁`）建议赋予相同的 `group: "starbucks"`；
   - `dataset.py` 会严格按 `group` 进行分层切分，确保同一 `group` 不会同时出现在 `train` 和 `val`/`test`，避免把“记住了某几家店名”误当成泛化准确率。

---

## 3. 输入到训练管线的标准数据格式

### 3.1 语料文件（JSONL 或 CSV）

**JSONL（推荐）**：每行一条 JSON 对象：
```json
{"text": "美团外卖-肯德基KFC宅急送", "labels": ["dining"], "split": "train", "lang": "zh", "group": "kfc", "weight": 1.0}
{"text": "扫二维码付款", "labels": [], "lang": "zh", "group": "noise_qr"}
```

**CSV**：UTF-8 逗号分隔，第一行为表头：
```csv
text,labels,split,lang,group,weight
"美团外卖-肯德基KFC宅急送",dining,train,zh,kfc,1.0
"扫二维码付款","",val,zh,noise_qr,1.0
```

| 字段 | 必填 | 说明 |
| :--- | :--- | :--- |
| `text` | 是 | 原始文本（无需预先手动做大小写或空白规范化，C++ 抽取器会统一执行 `basic_text_normalizer`） |
| `labels` | 否 | JSONL 为字符串数组（`[]` 表示噪声/OOD 样本）；CSV 为 `|` 分隔字符串（空串 `""` 表示噪声）。若该文件通过 `corpus.noise_files` 传入，会强制置空 `[]` |
| `split` | 否 | `train` / `val` / `test`。省略时由管线按 `group` 分层自动切分 |
| `lang` | 否 | 语种标记（可选元信息） |
| `group` | 否 | 去重/防泄漏分组键（如商户品牌名）；省略时默认使用规范化后的文本自身作为分组键 |
| `weight` | 否 | 样本权重（默认 `1.0`） |

### 3.2 类别配置 `categories.yaml`
```yaml
categories:
  - name: dining
    description: "餐饮美食、外卖、咖啡茶饮、快餐与餐厅消费"
    prompt: "Expenses for restaurants, takeout food delivery, coffee shops, and daily meals."
    # target_prior: 0.25   # 可选：用于 prior_calibrated 偏置校准
    # min_precision: 0.95  # 可选：覆盖全局 default_min_precision，用于 precision_targeted 校准
```
> 训练导出时，`categories` 的完整 `name`、`description`、`prompt` 以及校准后的 `bias` 会**一并写入**输出权重表（`.jsonl` / `.csv` / `.rlwt`）。

### 3.3 训练配方 `recipe.yaml`
参见完整示例：[examples/expense_zh_en/recipe.yaml](examples/expense_zh_en/recipe.yaml)。

---

## 4. C++ 特征抽取器构建与第三方库说明

C++ 特征抽取器位于 [extractor/](extractor/)，**无需引入任何额外第三方库**（仅使用 C++17 标准库 + POSIX 线程库，直接链接仓库内 `rena-core` 和 `rena-classifier-backend`）。

在仓库根目录构建：
```bash
cmake -B build -G Ninja
cmake --build build --target rena-lexical-extractor rena-test-lexical-extractor
./build/Debug/rena-test-lexical-extractor
```

---

## 5. Python 训练环境（`pipenv`）与常用命令

在 `tools/lexical_trainer/` 目录下初始化并运行：
```bash
cd tools/lexical_trainer
PIPENV_VENV_IN_PROJECT=1 pipenv install --dev
```

运行测试：
```bash
pipenv run pytest tests/test_pipeline.py -v
```

端到端训练消费分类示例（导出 `jsonl`、`csv`、`bin` 三种格式及 `eval_report.json`）：
```bash
pipenv run python -m trainer.cli train \
  --recipe examples/expense_zh_en/recipe.yaml \
  --out-dir output/expense_zh_en
```

查看、评估、无损互转权重表：
```bash
pipenv run python -m trainer.cli inspect --table output/expense_zh_en/expense_weights.rlwt --top 10
pipenv run python -m trainer.cli evaluate --table output/expense_zh_en/expense_weights.jsonl --corpus examples/expense_zh_en/sample_corpus.jsonl
pipenv run python -m trainer.cli convert --input output/expense_zh_en/expense_weights.rlwt --output output/expense_zh_en/converted.csv --format csv
```

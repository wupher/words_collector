# words_collector

从 Obsidian 日记的 `## 単語` 小节中收集日语、英语单词，统计出现次数，输出 CSV 或 SQLite。
另外提供 `words-sentences` 命令，可以调用本地 Ollama 模型为一个单词生成一个或多个例句。

只提取**单词本身**，不保存释义，方便后续交给本地 LLM 统一生成解释或例句。

## 环境准备

项目使用 [uv](https://docs.astral.sh/uv/) 管理 Python 版本、虚拟环境、依赖和打包，`pyproject.toml`、`.python-version`、`uv.lock` 都已提交到仓库。

```bash
# 安装 uv（已安装可跳过）
brew install uv

# 按 .python-version 准备解释器并创建 .venv、安装本项目（可编辑模式）
uv sync
```

运行代码只依赖标准库；`uv sync` 还会把项目本身装进 `.venv`，从而提供 `words-collector` 命令。

## 快速开始

```bash
# 默认读取 ~/Documents/minds/diary，输出当前目录的 words.csv
uv run words-collector

# 也可以直接运行脚本，效果相同
uv run python collect_words.py

# 指定目录
uv run words-collector /Users/fanwu/Documents/minds

# 同时输出 SQLite
uv run words-collector --sqlite words.db

# 额外按语言拆分文件：words_ja.csv / words_en.csv
uv run words-collector --split-by-lang

# 从当前目录的 words.csv 等概率抽取一个词条，也可指定分语言词库
uv run words-random
uv run words-random words_ja.csv
```

无需第三方依赖，Python 3.11+ 即可（读取 `config.toml` 需要标准库 `tomllib`）；具体版本由 `.python-version` 指定（当前为 3.13），uv 缺少时会自动下载。

## 输出格式

CSV（UTF-8-SIG，Excel 直接打开不乱码）：

```csv
word,lang,reading,num,first_seen,last_seen
戻る,ja,もどる,4,2026-10-23,2026-11-21
アンケート,ja,,3,2026-10-27,2026-11-09
cliffhanger,en,,2,2026-10-23,2026-11-09
抱く,ja,だく,2,2026-01-21,2026-10-12
抱く,ja,いだく,1,2026-10-12,2026-10-12
stand out,en,,1,2026-10-24,2026-10-24
```

| 列 | 说明 |
| --- | --- |
| `word` | 单词/短语 |
| `lang` | `ja` 或 `en` |
| `reading` | 日语注音（来自「かな」），没有则为空；英语为空 |
| `num` | 出现次数（每出现在一个词条中计 1 次） |
| `first_seen` | 最早出现的日记日期 |
| `last_seen` | 最晚出现的日记日期 |

SQLite 表名 `words`，字段相同，`PRIMARY KEY (lang, word, reading)`：

```sql
SELECT * FROM words ORDER BY num DESC;
```

同一个汉字词如果有多个读音（例如 `抱く「だく」` 和 `抱く「いだく」`），会按读音保留为两条，避免错误合并。只有一个读音时，带读音和不带读音的记录会合并成一条。

## 提取规则

只处理标题为 `単語` 的 Markdown 小节，`## 単語`、`### 単語`、`##  単語` 都可以。
小节在遇到同级或更高级标题时结束。

对每个顶层列表项：

1. 去掉项目符号、Markdown 粗体/反引号/链接。
2. 只取第一个分隔符之前的部分，分隔符包括 `:`、`：`、`;`、`；`、`=`、全角空格。
3. 去掉注音和附注（注音会单独记录到 `reading` 列）：
   - `返す「かえす」他動詞・五段` → `返す`（reading=`かえす`）
   - `維持「いじ」：NSURU` → `維持`（reading=`いじ`）
   - `cuisine(kwɪˈziːn): ...` → `cuisine`
   - `揚げ物「あげもの」deep-fried food` → `揚げ物`
4. 拆分并列词条：
   - `screw / nail` → `screw`、`nail`
   - `答え・答える` → `答え`、`答える`
5. 过滤句子（默认开启）：
   - 含 `。！？.!?` 的条目视为句子丢弃；
   - 日语超过 12 个字符、英语超过 5 个词视为句子丢弃；
   - 反引号包起来的例句（如 `` `長い会議に付き合う` ``）丢弃。
6. 默认只收集顶层条目，子列表里的相关词/例句不收集。
7. 语言判断：
   - 含平假名/片假名 → 日语；
   - 纯汉字 → 默认按日语处理（少数粤语/中文词条可能混入，见下文）；
   - 含拉丁字母且无 CJK → 英语。
8. 去重时日语忽略空白，英语忽略大小写；展示时英语统一小写。日语按 `词形 + 读音` 去重，因此同形异音词不会被合并。

## 常用参数

```text
directory               日记目录（默认 ~/Documents/minds/diary；传入 vault 根目录会自动进入 diary/）
-o, --output FILE       CSV 输出路径（默认 words.csv）
--sqlite DB             额外写 SQLite 数据库
--split-by-lang         额外生成 words_ja.csv / words_en.csv
--include-nested        同时收集子列表里的相关词（默认关闭）
--keep-sentences        保留句子（默认丢弃），此时也保留句末标点
--no-split-variants     不拆分 "screw / nail" 这类并列词条
--max-en-words N        英语超过 N 个词视为句子（默认 5）
--max-ja-chars N        日语超过 N 个字符视为句子（默认 12）
--exclude-file FILE     排除列表，每行一个词，# 开头为注释
```

## 排除个别词

如果某些词（例如混进来的粤语词条）不想保留，可以新建 `exclude.txt`：

```text
# 每行一个词
點行
學緊
我啲
```

然后运行：

```bash
uv run words-collector --exclude-file exclude.txt
```

## 后续给 LLM 生成释义

CSV 已经按 `num` 从高到低排序。可以把 `word,lang` 两列交给本地 LLM，生成 `definition` 后按 `word` 合并回去。例如：

```bash
uv run words-collector --split-by-lang
# 然后把 words_ja.csv / words_en.csv 送入本地模型
```

需要**例句**时可以直接用下面的 `words-sentences` 命令。

## 用本地 LLM 生成例句

`words-sentences` 通过 Ollama 的 HTTP API 调用本地模型，默认模型是 `translategemma`。
先确认 Ollama 正在运行，并已下载模型：

```bash
ollama serve            # 如果还没作为后台服务运行
ollama pull translategemma
```

然后传入一个英语或日语单词即可，程序会自动判断语言：

```bash
# 生成 1 个例句
uv run words-sentences cliffhanger
uv run words-sentences 戻る

# 指定数量，并加上编号
uv run words-sentences 戻る -n 3 --number

# 指定语言（自动判断失败时），以及例句难度提示
uv run words-sentences "stand out" -n 2 --lang en --level "CEFR B1"
uv run words-sentences 戻る -n 2 --lang ja --level "JLPT N3"

# 临时换用别的本地模型
uv run words-sentences 戻る -n 3 -m gemma4

# 输出 JSON，方便脚本继续处理
uv run words-sentences cliffhanger -n 2 --json
```

### 配置文件 `config.toml`

Ollama 地址、模型名、采样参数和提示词都放在 `config.toml` 里，可以随时修改，不用改代码：

```toml
[llm]
host = "http://127.0.0.1:11434"
model = "translategemma"
temperature = 0.7
timeout = 120.0

[prompt]
ja = """「{word}」という日本語の単語を使って、短く自然な日本語の例文を{count}個作ってください。{level}
例文だけを1行に1つ、番号を付けずに出力してください。"""

en = """Write {count} short, natural English sentence(s), each using the word "{word}".{level}
Output only the sentences, one per line, without numbering."""

[prompt.level]
ja = "（{level} 程度の学習者に分かる語彙と文法で）"
en = " Use vocabulary and grammar suitable for {level} learners."
```

提示词模板支持三个占位符：

| 占位符 | 含义 |
| --- | --- |
| `{word}` | 要造句的单词（必填） |
| `{count}` | 需要生成的例句数量（必填） |
| `{level}` | `--level` 的内容；未指定时为空字符串，具体文案由 `[prompt.level]` 决定 |

只写想改的部分即可，其余项沿用内置默认值（`config.toml` 里已给出完整示例）。
配置项写错名字、模板缺少 `{word}`/`{count}`、TOML 语法错误时，程序会给出明确提示。

配置文件查找顺序：

1. `--config FILE`
2. 环境变量 `WORDS_SENTENCES_CONFIG`
3. 当前目录下的 `config.toml`
4. 脚本所在目录的 `config.toml`
5. `~/.config/words_collector/config.toml`（或 `$XDG_CONFIG_HOME/words_collector/config.toml`）

都没有时使用程序内置的默认值（等同仓库里的 `config.toml`）。

参数优先级：**命令行 > 环境变量（`OLLAMA_MODEL` / `OLLAMA_HOST`）> `config.toml` > 内置默认值**。

输出默认每行一个例句，方便直接粘贴到日记里（`--number` 可加编号）：

```text
迷ったときは、まず戻ることを検討しましょう。
以前のバージョンに戻したい場合は、戻るボタンをクリックしてください。
計画通りに進まない場合は、戻ることも可能です。
```

`--json` 会输出：

```json
{
  "word": "cliffhanger",
  "lang": "en",
  "model": "translategemma",
  "sentences": [
    "The movie ended on a dramatic cliffhanger.",
    "She hates it when a show ends with a cliffhanger."
  ]
}
```

常用参数：

```text
word                    要造句的英语或日语单词/短语
-n, --count N           生成几个例句（默认 1）
--config FILE           指定配置文件（默认自动查找 config.toml）
-m, --model NAME        Ollama 模型（默认取 config.toml）
--lang auto|en|ja       例句语言（默认 auto，根据单词判断）
--host URL              Ollama 地址（默认取 config.toml）
--temperature F         采样温度（默认取 config.toml）
--seed N                随机种子，指定后可复现结果
--level LEVEL           难度提示，如 beginner / JLPT N3 / CEFR B1
--timeout SEC           请求超时（默认取 config.toml）
--json                  输出 JSON
--number                给例句加编号
```

也可以直接用环境变量设置默认模型和地址：`OLLAMA_MODEL`、`OLLAMA_HOST`（优先于 `config.toml`）。

如果 `words-sentences` 命令还没生效（例如修改 `pyproject.toml` 后尚未重新同步环境），可以直接运行脚本：

```bash
uv run python make_sentences.py 戻る -n 3
```

## 测试

```bash
uv run python -m unittest -v
```

## 打包

```bash
# 构建 sdist 和 wheel 到 dist/（已在 .gitignore 中忽略）
uv build

# 查看产物
ls dist/

# 可选：把构建出的 wheel 安装成全局命令
uv tool install dist/words_collector-0.1.0-py3-none-any.whl
```

## 项目结构

```text
pyproject.toml          uv / 打包配置，声明 words-collector / words-sentences 命令
.python-version         uv 使用的 Python 版本
uv.lock                 依赖锁定文件，建议提交
config.toml             Ollama 地址、模型名、采样参数和提示词模板
collect_words.py        单词收集逻辑（标准库实现）
make_sentences.py       调用 Ollama 生成例句（标准库 urllib 实现）
test_collect_words.py   单词收集的 unittest 测试
test_make_sentences.py  例句生成的 unittest 测试（用假 transport，不依赖 Ollama）
```

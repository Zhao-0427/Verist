# Verist

一个面向中文电子书质量校对场景的**本地中英交叉比对与复核工具**。  
针对中文电子书常见缺字、错字、漏段等问题，通过将英文原版与中文译本 EPUB 进行结构化对齐、确定性规则初筛、本地/外部模型复审与本地 Web 人工复核，最终无损导出修订版电子书。

> **说明**：本项目源自个人阅读校对需求，开发过程中结合 AI 编程工具协作完成模块化落地，本人主导需求拆解、功能与数据边界定义、安全校验审查及离线对照验收。本仓库为公开展示版，不包含任何受版权保护的电子书原文件、模型权重或本地私密评测样本。

---

## 核心特性与设计亮点

1. **端到端校对流水线**
   - `EPUB 安全解析` → `中英段落对齐（align.py）` → `确定性规则初筛（triage.py / guards.py）` → `模型复审（review.py / llm.py）` → `本地 Web 人工终审（web.py）` → `补丁校验与原字节无损导出（patch.py / epub.py）`
   - 同时提供 **CLI**、**本地 Web 界面**（FastAPI + Uvicorn）及 **STDIO MCP** 接口。
2. **外部文件解析安全边界（`src/verist/security.py`）**
   - EPUB 本质为 **ZIP 压缩包 + XHTML/XML**，处理不受信任的外部电子书存在经典文件与解析风险。`src/verist/security.py` 采用 Fail-closed（默认拒绝）设计，包含三层防护：
     - **路径与链接隔离（`ensure_within_root`）**：拦截 `..` 路径穿越与工作区越界，并通过 `os.lstat` 拒绝符号链接（Symlink）、Windows 重解析点（Reparse Point）与硬链接（`st_nlink > 1`）；*注：写入前再次校验，不防御同机高权限进程在校验与写入间隙发起的并发换链（TOCTOU）*。
     - **Zip Slip 防护（`validate_zip_member_path`）**：解压前拒绝空字节 `\x00`、绝对路径、反斜杠 `\`、盘符/冒号 `:`、`.` / `..` 路径段与重复斜杠 `//`。
     - **XXE 与 XML Bomb 防护（`create_safe_xml_parser`）**：显式配置 `lxml.etree.XMLParser` 关闭实体解析（`resolve_entities=False`）、禁用联网（`no_network=True`）、禁用外部 DTD 加载与校验（`load_dtd=False`, `dtd_validation=False`）、禁用容错与超大树（`recover=False`, `huge_tree=False`）。
3. **规则初筛 + 模型复审（候选降噪）**
   - 放弃直接用大模型通篇扫描全书的高开销做法，先由确定性规则完成初筛，再将精简后的高价值候选交给模型与人工复核；
   - 在两本本地测试书籍的隔离副本消融对照中，将待复审误报候选数分别由 **311 降至 198（-36.3%）** 与 **252 降至 133（-47.2%）**（该数据为候选降噪幅度，非带完整金标准标注的端到端准确率）。

---

## 项目结构

```text
Verist/
├── src/verist/
│   ├── security.py          # Fail-closed 安全边界：路径/链接隔离、Zip Slip、XXE 防护
│   ├── epub.py / patch.py   # EPUB 安全解包、文本提取与原字节透传导出
│   ├── align.py             # 中英双语段落结构对齐
│   ├── triage.py / guards.py# 确定性规则初筛、Unicode 脚本检查与降噪门卫
│   ├── review.py / llm.py   # 本地/外部模型复审编排
│   ├── web.py / static/     # 本地 Web 复核服务与前端静态资源
│   ├── cli.py / mcp_server.py # 命令行入口与 STDIO MCP 服务
│   ├── store.py / runtime.py# SQLite 状态持久化与后台任务调度
│   └── config.py            # 相对路径默认配置与 TOML 加载
├── tests/                   # 单元测试与无版权动态合成 EPUB 测试夹具（golden_epub.py）
├── pyproject.toml           # Python 3.11+ 项目与可选依赖声明（api / mcp / desktop / dev）
├── verist.example.toml      # 脱敏配置文件示例
└── LICENSE                  # MIT License（unicode_scripts.py 保留 Unicode License V3）
```

---

## 快速开始

### 环境要求与安装
- Python **3.11+**

```powershell
# 创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 安装基础依赖及 Web / MCP 可选组件
python -m pip install -e ".[api,mcp,dev]"
```

### 运行命令行与本地 Web 复核界面

```powershell
# 查看命令行帮助
verist --help
# 或不安装控制台入口，直接以源码运行：
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
python -B -m verist.cli --help

# 启动本地 Web 复核界面（仅监听本机回环地址）
python -B -m verist.cli web --host 127.0.0.1 --port 8765

# 启动 STDIO MCP 服务
python -B -m verist.cli mcp-serve
```

> 配置模型路径或工作区时，请复制 `verist.example.toml` 为本地未跟踪配置文件后按需修改（电子书与本地配置默认受 `.gitignore` 忽略）。

### 运行单元测试（纯合成夹具，无需真实电子书或 GPU）

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
python -B -m unittest discover -s tests -p "test_*.py"
```

> 所有测试均基于 `tests/golden_epub.py` 动态生成的无版权微型合成 EPUB，不依赖任何真实图书或外部大模型。
> - 核心安全边界、EPUB 解析/无损导出、规则初筛/门卫、Web 路由与 MCP 协议测试均已通过；
> - `test_v1_1_guards.py` 中的可选 Unicode 16.0.0 全量数据校验在缺少本地官方 UCD 数据集时会自动跳过；
> - `test_step2_adapters.py` 中存在 1 项历史低置信度合成对齐夹具与当前降噪规则的既有预期差异，待后续与上游同步更新。

---

## License

本项目采用 [MIT License](LICENSE) 开源（`src/verist/unicode_scripts.py` 遵循其文件头声明的 Unicode License V3）。

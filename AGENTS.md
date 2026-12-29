# AGENTS.md

## 先读

- `README.md`
- `docs/phy.md`
- `PROGRESS.md`

## 规则

- 这是公开的毕业设计项目；不写个人隐私/GPA/学校面试信息，不指向任何私有项目。
- 只做仿真，不编造实测数据；仿真结果必须可用 `python -m lora_phy sweep ...` 复现，固定 seed。
- 物理层参数（SF、带宽、符号长度）改动时同步 `src/lora_phy/chirp.py`、`docs/phy.md`。
- 数学推导和引用写在 `docs/phy.md`，代码注释只保留非显而易见的约定（如下标方向、归一化）。
- 未实现的功能在 README/PROGRESS 明确标注。

## 命令

```bash
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m lora_phy demod --sf 7 --snr -10
.venv\Scripts\python -m lora_phy sweep --sf 7 9 12 --symbols 200 --out output/ser.csv --summary output/ser.json
```

## 提交

- `feat:` / `fix:` / `docs:` / `test:` / `chore:` 前缀，中文描述。
- 先开 issue，再开分支 `feat/<issue>-<名字>`，PR 正文写 `Closes #<issue>` 并逐条对照验收标准。

# 参与贡献

感谢你愿意改进这个项目。提交贡献前，请先确认改动对应一个 issue，范围单一、可以独立验证。

## 开始之前

- 缺陷修复和小型文档改动可以直接提交 PR。
- 新功能、算法变更和地图数据变更请先通过 issue 讨论设计。
- `status/blocked` 的任务依赖尚未完成的设计，请先参与依赖 issue，不要绕过它直接实现。
- 提交代码即表示你同意代码按仓库的 MIT License 发布；不要提交无权贡献的代码、地图、图片或报告。

## 开发环境

项目主要在 Windows 的 Python 3.11+ 与 Tkinter 上开发和测试。

```powershell
git clone https://github.com/yxc0057-ops/astar-route-planner.git
cd astar-route-planner
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_demo.bat
```

从功能分支提交改动：

```powershell
git switch -c feat/short-description
```

## 提交前检查

完整测试通常需要约一分钟：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

提交前请确认：

- 新行为有测试，或 PR 中说明了无法自动测试的原因。
- 现有 30 项测试没有回归；涉及界面时还需手动运行 `run_demo.bat`。
- 算法改动附有与 Dijkstra、穷举结果或明确不变量的对照。
- 不修改无关模块，不混入格式化整个大文件造成的无关差异。
- 不提交 `.venv`、`__pycache__`、临时截图、日志、原始 PBF 或下载缓存。
- 不提交姓名、学号、电子邮件、密钥或本机绝对路径等个人信息。

## 代码约定

- 保持标准库可读风格，新增公共函数使用类型标注和简短文档字符串。
- 搜索、回放和路况规则放在 `search_lab.py`、`traffic_core.py` 等非界面模块，界面只负责展示和输入。
- 不在 Tkinter 回调中复制 A* 逻辑，不在寻路函数中读取界面控件。
- 回放记录采用增量变化，不为每一步复制完整的 Open、Closed 表。
- 默认关闭的新功能不得改变原有自由流通行、路线和测试结果。
- 新的说明文字保持简短；用户界面优先显示状态和结果，不写大段解释。

## 地图与数据

- 新的地图或衍生图必须说明来源、获取日期、处理步骤、许可和署名。
- OpenStreetMap 数据继续按 ODbL 1.0 提供，代码的 MIT License 不覆盖地图数据。
- 不要静默替换现有地图，也不要在没有缓存和失败提示时引入联网请求。
- 在线功能必须遵守提供方的使用条款、限流和署名要求，离线模式必须始终可用。

## Pull Request

PR 应关联 issue，保持较小且便于审查。界面改动附上修改前后截图；算法改动说明复杂度、正确性依据和新增测试。审查意见修改后再由维护者合并，不绕过 CI 或强制推送主分支。

# Iris 分类器可视化实验

深圳大学 Python 程序设计实验报告（项目二）。仓库里有报告源码 `main.tex`、实验项目源码和生成的图表。

## 内容

- `main.tex`：实验报告源码，用 XeLaTeX 编译。封面信息已填写，正文包含任务一至四的图表、验证结果和讨论。
- `figs/`：报告直接引用的七张图（`main.tex` 用 `\graphicspath` 从这里取图，文件为无透明通道的 RGB PNG）。
- `report_build.zip`：只含 `main.tex` 和 `figs/` 的最小编译包，可直接拖到 Overleaf 新建项目。
- `report.pdf`：当前编译版实验报告。
- `project2-visualization-student/project2-visualization-student/`：实验项目，包含 `main.py`、`tasks.py`、`extension.py`、数据与输出图。

## 生成图表与编译

先安装依赖，在项目目录下运行：

```bash
cd project2-visualization-student/project2-visualization-student
python -m pip install -r requirements.txt
python main.py --completed
python extension.py
```

核心程序在 `outputs/` 生成任务 1–3 的六张图，扩展程序生成 `training_history.png`。把 `outputs/` 里新生成的图复制到根目录的 `figs/`（文件名保持不变），再用 XeLaTeX 编译 `main.tex`，编译两次以确定图号、表号和批阅框位置。

## 实验设置

二维分类使用 Iris 的花瓣长度和花瓣宽度，采用 105/45 分层训练/验证划分（随机种子 42），比较逻辑回归与随机森林，验证准确率分别为 91.1%（41/45）和 95.6%（43/45）。三维部分在全部 100 个 versicolor/virginica 样本上拟合二分类逻辑回归，展示决策平面与概率探针。任务四扩展读取随附的 301 轮训练/验证准确率历史。

# Iris 分类器可视化实验

本仓库包含深圳大学 Python 程序设计实验报告 LaTeX 源码及项目实现。报告模板来自随附的 SZU LaTeX 模板；编译请使用 XeLaTeX。

## 内容

- `main.tex`：实验报告源码。编译前需运行下方命令生成图表；封面个人信息和本人贡献请按实际情况填写。
- `project2-visualization-student/project2-visualization-student/`：实验项目源码、依赖及训练历史数据。

## 运行

```bash
cd project2-visualization-student/project2-visualization-student
python -m pip install -r requirements.txt
python main.py --completed
python extension.py
```

核心程序会在 `outputs/` 生成任务 1–3 的六张图；扩展程序会生成训练历史图。返回仓库根目录后，用 XeLaTeX 编译 `main.tex`。

## 实验设置

二维分类使用 Iris 的花瓣长度和花瓣宽度，采用 105/45 分层训练/验证划分（随机种子 42），比较逻辑回归与随机森林。三维图展示在全部 100 个 versicolor/virginica 样本上拟合的二分类逻辑回归模型。Task 4 扩展读取随附的训练/验证准确率历史 CSV。
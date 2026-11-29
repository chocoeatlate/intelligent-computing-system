# LaTeX 实验报告

报告按题目、算法理论介绍、代码介绍与实验过程、实验结果分析、自己的见解五部分组织。

## 目录内容

- `main.tex`：报告正文入口。
- `sections/`：五部分正文。
- `figures/`：报告引用的实验图像。
- `tables/`：由实验结果生成的表格。
- `evidence/`：数值材料及来源校验记录。
- `main.pdf`：编译后的最终报告。

## 编译指令

安装支持中文的 TeX Live 或 MiKTeX，在本目录运行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

Linux 终端和 Windows PowerShell 均可使用以上命令。

# LaTeX 实验报告

正文入口为 `main.tex`，五部分正文在 `sections/`。报告依据服务器实际结果编写，图表在 `figures/`、生成表在 `tables/`、数值摘要和来源校验清单在 `evidence/`。

使用 XeLaTeX 编译，不需要 shell-escape：

```powershell
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

本地结果为 `main.pdf`。实验本身在 `mastlab8_jump1` 的 `/mnt/sdb/xy/智能计算系统` 完成；数据、模型、训练日志和完整复现代码由服务器工程与私有仓库保存，本目录不执行实验。

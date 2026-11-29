# 面向矩阵参数的优化算法演进综述

课程综述按 Adam/AdamW → Shampoo → SOAP → Muon 梳理设计联系，比较更新几何、状态存储、计算复杂度与理论结论。正文包含病态矩阵分解、完整 ResNet-18 图像分类、Tiny Shakespeare 语言模型、更新谱与 NS 深度消融。

- [提交版 PDF](output/pdf/Matrix_Optimizer_Survey.pdf)
- [LaTeX 主文件](report/main.tex)与[各节源码](report/sections)
- [参考文献](report/references.bib)
- [五张矢量图](output/figures)：fig1.pdf 至 fig5.pdf
- [图像与分解原始记录](output/revision)、[语言模型原始记录](output/results/language)

PDF 中的结论对应现有测量。此轮改稿没有追加训练。Shampoo、SOAP 通过原始文献展开理论与结构比较；实测基线为 SGD、AdamW 和 Muon。

## 绘图与编译

已有完整记录时，在具备 NumPy、Matplotlib、Pillow、pypdf、中文 TeX Live 和 Poppler 的 Linux 环境执行：

```bash
python plot.py
bash scripts/build_report.sh
python scripts/verify_artifacts.py
python scripts/render_review.py
```

绘图脚本独立读取原始记录。图 2 的时间轴为累计训练计算时间，表中已删除达标步数和步数比。图 5 和语言模型表由原有三种子记录重新生成。生成的 `Matrix_Optimizer_Survey.pdf` 与 `main.pdf` 内容相同；旧题目下的文件保存在历史版本中。

Windows 只重新编译时可使用 `scripts/build_report.ps1`。所有图像导出为嵌入 TrueType 字体的矢量 PDF。编译顺序为 XeLaTeX → BibTeX → XeLaTeX → XeLaTeX。

## 实验设置

ResNet-18 保留原始 7×7 stem、max-pool 和完整 [2,2,2,2] 残差块，共 11,181,642 个参数。CIFAR-10 划分为 45,000/5,000/10,000，正式种子 0/1/2，各训练 3 epoch、1056 次更新。五个 K 值为 0/1/3/5/7，K=5 与主比较共享，总计 21 次正式图像运行。模型与优化器实现位于 `experiments/vision_model.py`，训练入口为 `train.py`。

矩阵分解使用 32×32 双因子和条件数 1e4 的目标矩阵，三个优化器、三个种子，各训练 3000 步。语言模型为两层、宽度 64 的字符 Transformer，每个配置三个种子，各训练 1500 步。

图像实验来自 H20；语言模型时间来自 CPU，分别按各任务内部解释。原始记录保留运行环境、测量字段和数值校验信息，以供复现；论文只呈现研究相关设置和结果。训练脚本仍保留共享机器上的资源限制。

若需要重新训练，请在 Linux CUDA 服务器的独立项目副本中运行，先选择合适 GPU 和四个 CPU 线程：

```bash
export MUON_GPU=2 MUON_CPUSET=119,95,25,72
bash scripts/reproduce_h20.sh
```

GPU/CPU 编号应按当前机器负载调整。复用可用的 CUDA PyTorch，`requirements-lock.txt` 属于早期 CPU 实验环境。数据来源见 `data/manifest.json` 与 `data/cifar10/manifest.json`，下载包与检查点不上传仓库。第三方代码来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

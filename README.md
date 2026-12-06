# 健康大数据实践课程

课程按讲次整理。每讲的 `课件/` 存放讲义、学生工作单与实验材料，`作业/` 存放 Word 作业。第 10、11 讲的绘图代码、实验结果和图表原图也放在各自的作业目录。

## 项目目录

```text
健康大数据实践课程/
├── README.md                 # 项目目录与课程索引
├── AGENTS.md                 # 课程项目规则
├── .gitignore                # Git 忽略规则
├── session2-变量类型/
│   ├── 课件/
│   └── 作业/
├── session4-统计检验/
├── session5-多重检验/
├── session6-机器学习/
├── session7-线性模型/
├── session8-svm/
├── session9-集成学习/
├── session10-过拟合/
└── session11-过拟合的对抗/
```

各讲按需在 `课件/` 下设置 `data/`（实验数据）、`notebook/` 或 `notebooks/`（Jupyter 笔记本）、`slides/`（幻灯片）、`scripts/`（实验脚本）和 `assets/`（图表与配套数据）。

## 课件与作业索引

| 课程目录 | 课件内容 | 课件入口 | 作业文件（Word） |
| --- | --- | --- | --- |
| [第 2 讲](./session2-变量类型/) | 变量类型、测量尺度与数据预处理 | [课堂幻灯片](./session2-变量类型/课件/chap2_data.pptx) | [变量类型工作单](./session2-变量类型/作业/v2_pbl-data-types-student-worksheet_刘子强.docx) |
| [第 4 讲](./session4-统计检验/) | 高维基因表达数据与降维 | [学生材料与阅读顺序](./session4-统计检验/课件/README.md) | [假设检验工作单](./session4-统计检验/作业/pbl-hypothesis-student-worksheet.docx) |
| [第 5 讲](./session5-多重检验/) | 多重检验校正、假发现与检出力 | [多重检验实验笔记本](./session5-多重检验/课件/notebooks/multiple-test-lab.ipynb) | [多重检验工作单](./session5-多重检验/作业/student-worksheet.docx) |
| [第 6 讲](./session6-机器学习/) | 朴素贝叶斯分类、模型训练与评估 | [学生工作单](./session6-机器学习/课件/student-worksheet.md) | [机器学习工作单](./session6-机器学习/作业/worksheet.docx) |
| [第 7 讲](./session7-线性模型/) | 逻辑回归与线性判别分析（LDA） | [线性模型实验笔记本](./session7-线性模型/课件/notebooks/linear-models-lab.ipynb) | [线性模型工作单](./session7-线性模型/作业/worksheet_刘子强.docx) |
| [第 8 讲](./session8-svm/) | 支持向量机（SVM）的分类边界、间隔与核函数 | [SVM 实验笔记本](./session8-svm/课件/svm-lab.ipynb) | [SVM 工作单](./session8-svm/作业/worksheet.docx) |
| [第 9 讲](./session9-集成学习/) | 自助抽样、随机森林与提升法 | [数据与实验说明](./session9-集成学习/课件/README.md) | [集成学习与 Bootstrapping 作业](./session9-集成学习/作业/作业_集成学习与Bootstrapping.docx) |
| [第 10 讲](./session10-过拟合/) | 欠拟合与过拟合的识别、数据泄露与模型验证 | [课件说明](./session10-过拟合/课件/README.md) · [已完成的工作单](./session10-过拟合/课件/student-worksheet.md) | [欠拟合与过拟合实验报告](./session10-过拟合/作业/作业_欠拟合与过拟合的识别.docx) |
| [第 11 讲](./session11-过拟合的对抗/) | L1、L2 与弹性网正则化，嵌套交叉验证、概率校准与外部验证 | [课件说明](./session11-过拟合的对抗/课件/README.md) · [学生工作单](./session11-过拟合的对抗/课件/student-worksheet.md) | [正则化与验证策略实验报告](./session11-过拟合的对抗/作业/作业_正则化与验证策略.docx) |

索引采用项目目录的讲次。`session4-统计检验/` 中的课件题为《第四课 高维数据与降维》。第 5 至第 11 讲的课件沿用原编号，依次标为第 6 至第 12 讲。

## 实验报告配套材料

- 第 10 讲　[代码](./session10-过拟合/作业/代码/) · [实验结果 CSV](./session10-过拟合/作业/实验结果/) · [图表原图](./session10-过拟合/作业/图表/)
- 第 11 讲　[绘图代码](./session11-过拟合的对抗/作业/代码/) · [实验结果](./session11-过拟合的对抗/作业/实验结果/) · [按题汇总表](./session11-过拟合的对抗/作业/实验结果/汇总表/) · [图表原图](./session11-过拟合的对抗/作业/图表/)

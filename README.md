# Multi-Omics Application

独立整理版项目，入口接入 My_model 和 fit_my()。现有模型文件和训练函数原样保留。训练包同时包含数据加载、配置处理、损失工具、聚类评估、日志和 checkpoint 支持。

| 位置 | 内容 |
| --- | --- |
| scmaf/my_model.py | 完整的自定义模型定义 |
| scmaf/trainer.py | 原样摘取的 fit_my() 和共用训练、评估辅助函数 |
| train.py、scmaf/cli.py | 命令行入口和单次、多次运行流程 |
| config/multiomics/ | 原项目的多组学配置文件 |
| data/spector.h5 | Spector 输入数据，可与现有配置一起运行 |

## 运行 Spector

使用已有的 scmaf312 环境，在本项目目录运行：

    python train.py --config config/multiomics/spector.yaml --model_select My_model --device auto

Spector 的 My_model 默认路径是现有的无蒸馏加权神经谱训练。运行结果默认写入本项目的 outputs/。其他数据集需要准备各配置所引用的输入文件，也可通过 --data-path 指定路径。

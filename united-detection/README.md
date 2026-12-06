# united-detection 三通道工况异常检测

本模块对 16 Hz 记录中的 `N_TC`、`K1`、`K2` 做离线异常检测。它回答两个问题：三路转速接下来应如何变化，以及给定其中两路时，第三路应处于什么水平。一次运行输出逐点偏差、八类工况的异常分和每个文件的告警判定。HTML 报告可以从文件总分直接定位到具体工况、时刻和通道。

查看本机已有结果：[三通道交互报告](output/results/report.html) · [逐文件分数](output/results/file_scores.csv) · [分工况明细](output/results/phase_scores.csv)。这些链接使用本机实验产物；仅有源码的检出可按下文生成。

## 1. 运行入口

| 入口 | 用途 |
| --- | --- |
| [experiment.py](experiment.py) | 读取数据、识别工况、构造窗口、训练、校准阈值和推理 |
| [models.py](models.py) | TCN 残差块、Transformer 注意力、联合预测头、跨通道预测头和可选对比损失 |
| [report.py](report.py) | 读取推理输出，生成按文件比较的 HTML 和用于定位的波形图 |
| [conditions.py](../draw/backend/conditions.py) | 从完整记录识别工况及其原始行号、时间边界 |
| [csv_columns.py](../draw/backend/csv_columns.py) | 定义必要列、支持的文件扩展名和列名映射规则 |

## 2. 在 Windows 上运行

以下 PowerShell 命令从仓库根目录执行。使用包含 CUDA 版 PyTorch、NumPy、pandas 和 Matplotlib 的 Python 环境。本机这次实验复用了已有环境，其他机器把 `$py` 替换为自己的解释器路径。依赖列表见 [requirements.txt](requirements.txt)。

```powershell
Set-Location E:/work/plot
$py = 'E:/experience/Wireless-Signal-Anomaly-Detection/.venv/Scripts/python.exe'
$models = @('TCN+Transformer', 'TCN+Transformer+CL')
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda'))"
```

**直接用已有权重推理。** 将待分析文件放入 `data/test/`。推理会读取其中全部 CSV/TXT。下面将新结果放到权重目录的同级目录，保留已有报告；这种布局也方便报告读取权重中的通道尺度，解释峰值来源。

```powershell
$run = 'united-detection/output/models'
$out = 'united-detection/output/results-new'
& $py united-detection/experiment.py --checkpoints $run --device cuda --models @models --data data --eval-batch-size 256 --output $out
& $py united-detection/report.py $out --training-data data
Start-Process "$out/report.html"
```

**从头复现三通道训练。** 改用新的运行目录。当前实验每个模型训练 3 轮，批大小 256，开启 BF16 混合精度。训练结束后，用下列同一组变量执行推理和出报告命令。

```powershell
$run = 'united-detection/runs/three-channel-run-01'
$out = "$run/test"
& $py united-detection/experiment.py --train-all --device cuda --models @models --data data --epochs 3 --batch-size 256 --eval-batch-size 256 --bf16 --output $run
& $py united-detection/experiment.py --checkpoints $run --device cuda --models @models --data data --eval-batch-size 256 --output $out
& $py united-detection/report.py $out --training-data data
```

| 选项 | 行为 |
| --- | --- |
| `--train-all` | 正常与异常文件都参与联合预测训练，训练步长 1，无留出集。训练后对训练文件评分和校准阈值，测试推理另行调用。 |
| `--train-only` | 使用正常文件训练，训练窗口按步长 16 取样。可加 `--calibrate-abnormal` 用异常文件选择阈值。 |
| 默认模式 | 使用正常文件训练。有 `data/test` 文件时，同一命令还会推理并输出测试结果。 |
| `--checkpoints DIR` | 从目录读取所选模型的部署权重，使用其中的标准化参数、基线和阈值。推理输出目录须与权重目录不同。 |
| `--models` | 可选 `TCN`、`TCN+Transformer`、`TCN+Transformer+CL`，默认三种都运行。本次只有后两种权重，因此推理也要显式选择。 |
| `--epochs`、`--batch-size` | 默认上限 30 轮、批大小 64。每轮保存断点。沿用训练参数、数据和输出目录，加 `--resume` 可从已完成轮次恢复。`--epochs` 指总轮数。 |
| `--eval-batch-size` | 控制评分时每批处理的窗口数。显存不足时可调小。 |
| `--device`、`--bf16` | 显式指定 `cuda` 时脚本会检查设备。BF16 用于训练且要求设备支持；CPU 可用 `--device cpu` 并省略 `--bf16`。 |

## 3. 数据格式与工况边界

数据根目录下的 `normal/` 放正常参考文件，`abnormal/` 放已标注异常文件，`test/` 放待评分文件。每个文件对应一条连续记录，扫描限各目录的直接子文件。程序可识别逗号、制表符、分号分隔的 CSV/TXT，支持 UTF-8、带 BOM 的 UTF-16/32 及 GB18030。其他编码可通过 `--encoding` 指定。

| 列 | 用途 |
| --- | --- |
| `T` | 时分秒及小数秒，例如 `08:01:22.125`。用于检查采样连续性和定位原始时间。 |
| `H_p` | 高度。供工况识别使用。 |
| `N_TC`、`K1`、`K2` | 三路数值测量，同时用于工况识别和模型训练、推理。模型按此顺序保存各通道参数。 |

输入表头不同时，通过 `--column-map mapping.json` 提供“标准列名 → 文件实际列名”的 JSON。例如 `{"T":"采样时间","H_p":"高度","N_TC":"冷却器转速"}`，其余同名列可省略。训练和推理应使用对应数据的列名映射及相同的物理单位。

程序先在完整记录上划分工况，再从下表中的连续片段切窗口。

| 顺序 | 工况 | 文件总分权重 |
| --- | --- | ---: |
| 1 | 顺序启动 | 2 |
| 2 | 起飞前热身 | 2 |
| 3 | 空中爬升 | 1 |
| 4 | 空中高度平稳 | 1 |
| 5 | 空中下降 | 1 |
| 6 | 空中缓降 | 1 |
| 7 | 停机前待机 | 1 |
| 8 | 共同停机降速 | 1 |

窗口长度为 256 点（16 秒）。工况变化、时间间隔偏离 62.5 ms 超过 2 ms、时间无效或任一模型通道缺失，都会切断窗口。一个长度为 L 的有效连续片段最多产生 `max(L − 256, 0)` 个预测点。每段前 256 点提供历史，新一段重新累积。未入选工况中的事件不在检测覆盖范围内，尤其在排查“启动失败”时，应先核对原始时间是否落入保留片段。[工况识别实现](../draw/backend/conditions.py)

## 4. 三路信号如何进入模型

三路分别使用正常训练文件在保留工况内的有效样点拟合均值、标准差。每个时刻的输入有六个特征，即三个标准化数值和三个通道可见标志。遮住一路时，该路数值和可见标志同时置零。TCN 使用 32 个隐藏通道、7 个残差块和从 1 到 64 的倍增膨胀率。Transformer 版本加入位置编码和 4 头注意力，用窗口最后一个位置查询整段历史。

| 任务 | 目标时刻 t 能看到的数据 | 输出 |
| --- | --- | --- |
| 联合预测 `joint` | 截至 t−1 的 256 点三路历史 | t 时刻的三个预期值 |
| 跨通道估计 `cross` | 截至 t 的 256 点历史，目标通道在整段内遮住 | 用另外两路估计目标通道在 t 时刻的值 |

例如，检查 `N_TC` 时，跨通道分支只看到 `K1` 和 `K2` 的历史及当前值。即使 `N_TC` 已持续低速，只要双发波形仍对应较高的正常转速，这个分支仍可给出较高预期。推理时对三个通道轮流遮挡，每个时刻得到三项联合预测残差和三项跨通道残差。

训练时联合预测使用 Huber 损失。跨通道任务每个窗口随机遮一路，仅正常文件计入该项损失。带 CL 的版本额外加入权重 0.1 的对比损失：同一窗口的两份带噪视图构成正样本，同文件内重叠窗口从负样本候选中排除。优化器为 AdamW，学习率 0.001，随机种子 42。早停监控训练集上的联合预测损失与跨通道损失之和；连续 3 轮未改善即停止，最终恢复该指标最低时的权重。CL 项参与梯度更新，早停指标只累计两项预测损失。

## 5. 从残差到告警

1. **逐点分数。** 对每个工况，在正常训练窗口上为六项绝对残差分别计算 P99，作为各自的参考尺度。每一点将六项绝对残差分别除以对应尺度，取最大比值为该点的异常分。尺度下限为 `1e-6`。
2. **工况分数。** 对一个文件在该工况的逐点分数取 P99。再除以正常训练文件各自同工况 P99 的中位数，得到该文件的工况分。分数 2 表示该统计量约为正常参考的两倍。
3. **文件分数。** 用上表权重对可评分工况做加权平均，分母为实际参与的权重之和。`coverage=7/8` 表示七类工况获得分数。`top_phase` 是“权重 × 工况分”最大的工况。
4. **告警。** 文件分严格大于该模型保存的阈值时告警。有正常与异常标注分数时，脚本在观测分数和 0 中选取使正常判对比例与异常检出比例之和最大的阈值，并列时取较大值。只有正常分数时使用其最大值。

## 6. 用 HTML 定位异常

报告横轴是完整文件名，纵轴是文件异常分数。同一文件的各模型柱并排显示，同色虚线标示对应模型的文件阈值。点击文件名展开全程波形与八工况明细。点击带叹号的告警柱，页面会定位到对应模型的局部波形。

定位先取最大加权贡献工况，再找到该工况内逐点分最高的点，沿原始连续采样行向两侧寻找包含峰值、持续超出正常工况参考值的片段。阴影为该片段，竖线为峰值。局部图显示逐点分数以及三路实测、联合预测、跨通道预期。**图中的局部参考线使用工况基线，顶部柱图中的线使用文件告警阈值**，二者作用于不同层级。报告给出的是一段用于复核的高偏差区间，实际故障起止和原因还需结合原始记录判断。

报告在推理目录的上一级或同级的 `models/` 中查找对应 `model-*.pt`，匹配模型、通道顺序和基线后，可给出峰值由哪一项残差主导。`--training-data data` 用同名文件及 SHA-256 核对正常、异常标签。复制 HTML 到其他位置时，连同旁边的 PNG 一起复制；“在 draw 打开”链接依赖本机另行运行的 draw 服务，默认地址为 `http://127.0.0.1:8765`，可用 `--draw-url` 指定。

## 7. 输出文件速查

| 文件 | 什么时候看 |
| --- | --- |
| `model-2.pt`、`model-3.pt` | 部署推理权重，分别对应 Transformer 版和 Transformer+CL 版，包含三路标准化参数、分工况尺度、基线及阈值。纯 TCN 编号为 1。 |
| `training-*.pt` | 训练断点，含当前轮、最优权重、优化器、随机状态和输入标识。用于 `--resume`。 |
| `split.json`、`phases.json` | 查看本次调用的文件清单、窗口数、通道、工况权重，以及保留片段在原始记录中的边界。纯推理输出的训练窗口数为 0；训练参数看训练目录。 |
| `summary.json` | 查看各模型阈值、阈值来源和工况基线。训练目录还记录参考文件分数。 |
| `file_scores.csv`、`phase_scores.csv` | 分别查看文件总分、判定、覆盖，以及逐文件逐工况的有效点数、P99、基线、权重和加权贡献。 |
| `point_errors.csv` | 按 `file`、`row`（从 0 起的原始数据行号）、`time` 和 `elapsed_seconds` 定位。模型同名列存逐点分，`模型_任务_通道_expected` 和 `..._residual` 存原单位的预期值与有符号残差（实测减预期）。 |
| `sample.png`、`report.html`、`channel-estimates-*.png`、`event-*.png` | 首个测试文件的概览图、交互报告、各文件三路波形和告警局部图。后面三类由报告脚本生成。 |

## 8. 本机实验记录

`output/models/` 存放部署权重、训练断点和训练日志。`output/results/` 存放推理 CSV、报告和波形图。

[三通道训练清单](output/models/split.json)记录了 17 个正常文件和 1 个异常文件，共 1,557,955 个有效训练窗口。两组模型均在 CUDA 上完成 3 轮全量训练。此次 `data/test` 的 18 个文件与训练文件逐字节一致，表中为**样本内回放**；文件阈值也使用了这批带标签的分数。

| 模型 | 0031 文件分 | 文件阈值 | 正常文件误报 | 最大贡献工况 |
| --- | ---: | ---: | ---: | --- |
| TCN+Transformer | 2.8137 | 1.7608 | 0 / 17 | 起飞前热身 |
| TCN+Transformer+CL | 2.8123 | 1.7232 | 0 / 17 | 起飞前热身 |

两组均定位到 `0031` 的 `N_TC` 跨通道偏差。基础模型的局部片段为 18:06:53.938–18:09:30.250，峰值实测 316、预期约 67,162。CL 模型的局部片段为 18:06:53.938–18:09:44.000，峰值实测 288、预期约 67,663。[基础模型局部图](output/results/event-8-1.png) · [CL 模型局部图](output/results/event-8-2.png)


## 9. Docker 与排查

仓库内的 [Dockerfile](Dockerfile) 使用 CPU 版 PyTorch，构建上下文为仓库根目录，以便复制共享工况识别代码。本机上述 CUDA 实验使用原生 Python 环境。下面的 PowerShell 命令展示 CPU 镜像的构建入口和参数帮助。

```powershell
docker build -f united-detection/Dockerfile -t united-detection:cpu .
docker run --rm united-detection:cpu --help
```

| 现象 | 检查位置 |
| --- | --- |
| 找不到 `model-1.pt` | `--models` 默认为三种模型。只训练了 2、3 号时，推理命令显式指定对应的两个模型。 |
| 文件有记录但有效窗口为零 | 检查采样率、时间格式、五个必要列和保留工况片段长度。连续片段至少要有 257 个有效点才能产生一个预测目标。 |
| 工况缺分或文件覆盖不足 | 查看 `phase_scores.csv` 和 `phases.json`，核对工况是否出现、是否有有效点及正常基线。缺分工况从文件加权平均中排除。 |
| 标准化参数无效 | 查看正常文件在保留工况内是否存在有效样点，以及每个通道是否有非零标准差。 |
| 希望更换测试批次 | 用 `--data` 指向包含新 `test/` 的数据根目录，复用原 `--checkpoints` 权重目录，并选择新的推理输出目录。 |

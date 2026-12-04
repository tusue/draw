# 飞参趋势绘图迁移包

从 `E:/work/TSExpert-alpha-main` 的“数据资产 → 飞参数据 → 曲线分析”提炼。无需原平台数据库、登录、模型或数据资产服务。未修改原平台代码。

## 原图如何绘制

- `src/components/DataTrendAnalysis.tsx`：React + Ant Design 的参数多选、滤波对比和图例状态；最多 10 个参数、8 个滤波方案。
- `src/components/AxisPlot.tsx`：react-plotly.js / Plotly 折线图，支持时间与原始行索引切换、滚轮与拖动缩放、悬浮提示。原始线蓝色点线（宽 1.3），滤波线实线（宽 2），高度 500。
- `backend/series.py`：绘图页面使用 `sampling='full'`，按文件行序读取全部数据点。时间列会转换成 Plotly 可正确排布的 x：纯 `HH:MM:SS.mmm` 转成毫秒（时钟轴），完整日期时间转成毫秒（日期轴），数值时间转成数值轴，其他字符串回退类别轴（并限制刻度数量）。
- `backend/filtering.py`：从生产代码提取的中值、移动平均、Savitzky–Golay、Butterworth 低通/高通/带通、陷波。每个方案独立处理完整原始序列，页面绘制全部结果。

横坐标不再把时间字符串当类别轴：时钟时间按 `HH:MM:SS` 显示，日期时间自动格式化，数值时间按数值轴。演示数据（秒数）也走数值轴。若时间列无法解析（混合文本、空值），才回退类别轴并限制为约 10 个刻度。空值或无穷值显示为曲线缺口；滤波遇到无效输入则报告逐列错误。

## 运行独立示例（PowerShell）

依赖和缓存优先放 D 盘；以下命令不会执行安装迁移。运行前需要现有 Node.js/npm 和 Python。

```powershell
cd E:/work/plot/draw
python -m venv D:/venvs/TSExpert-draw
D:/venvs/TSExpert-draw/Scripts/python.exe -m pip install --cache-dir D:/cache/pip -r requirements.txt
npm install --cache D:/cache/npm
D:/venvs/TSExpert-draw/Scripts/python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8765
```

另一个终端：

```powershell
cd E:/work/plot/draw
npm run dev
```

打开 Vite 输出的本地地址。默认是明确标注的合成数据，不包含截图原始数据。使用自己的 CSV：在页面顶部点“选择文件夹”，弹窗里从盘符逐级进入（支持粘贴路径回车直达，带“含 CSV”标记的文件夹直接有数据文件），点“选择此文件夹”即可，无需重启。也可用环境变量预设初始目录：

```powershell
$env:DRAW_DATA_DIR = 'E:/your-project/data'
```

服务会**递归列出**所选目录及其所有子目录下的 `.csv`（按相对路径排序，文件下拉框显示相对路径），页面“数据文件”下拉框选择；文件 ID 即排序后的序号。可在多个浏览器标签页打开同一地址，各自选择目录和文件。刷新标签页会恢复该页的目录和文件。新标签页以已有的 local_state.json 或 DRAW_DATA_DIR 为初始目录，并优先选择首个含时间列的 CSV。文件在磁盘上被修改后（修改时间变化）服务会自动重新读取，无需重启。时间列自动识别常见列名（`时间`、`时间戳`、`time`、`timestamp` 等），也可手动切换；元数据接口会按时间列估算采样率，页面自动填入滤波面板的“原始采样率 Hz”。示例 CSV 使用 pandas 默认 UTF-8 读取；其他编码在 `backend/server.py` 的 `pd.read_csv` 中显式设置。仅作为本地迁移示例，不包含认证和多人存储。

> 页面显示全量折线，并可滚动缩放查看局部细节。单文件几十万行时，同时绘制多个参数和滤波方案会增加等待时间。

注意：`GET /api/browse` 会浏览本机目录结构，仅供本机使用，不要把端口暴露到局域网或公网。

## 移到另一个 React 项目

1. 复制 `src/components`、`src/api`、`src/hooks`、`src/types`（或整个 draw 目录）。依赖见 package.json。
2. 在外层提供 `QueryClientProvider`。接入 `DataTrendAnalysis`，传入 `dataFileId`、`columns`、`numericColumns`、`timeColumn` 和 `onColumnsChange`。可参考 `src/main.tsx`。
3. 修改 `src/api/client.ts` 的 base/请求逻辑。示例返回纯 JSON；原平台若返回 `{data: ...}` 包装，需在适配器解包。鉴权、错误提示和请求头在这里对接。
4. `src/api/data.ts` 是曲线接口契约。GET `/data/files/{id}/series` 和 POST `/data/files/{id}/series/filter` 返回 `columns,time_column,x_kind,sampling,limit,total_rows,indices,series,comparisons,issues`。`x_kind` 为 `clock`/`datetime`/`numeric`/`category`/`index`，`x` 随之是毫秒数、数值或字符串。页面请求 `sampling=full`，此时 `limit` 等于总行数。直接调用接口时，省略 `sampling` 仍默认采用 `peak`（保峰）。series 每项为 `{column,x,y,comparison_id,comparison_name}`；原始线的 comparison_id 为 null。
5. Python 项目直接 `from backend import build_series`，调用 `build_series(frame, ['pressure'], comparisons=[], time_column='time')`。传入自己的 DataFrame 即可，无需 FastAPI。每方案格式 `{id,name,filter_config}`，配置格式见滤波面板导出的 JSON。频域滤波必须填写原始采样率，使用离线零相位处理。
6. 方案保存在浏览器 localStorage（按当前 origin 隔离），配置校验调用 Python。需要多人共享时替换 `src/api/filter.ts`。导入 JSON 不再写原平台数据库。

数据切换后保留滤波方案并按新数据计算；缓存使用 0 staleTime，数据在原 ID 下变更后，调用方仍应主动 invalidate 对应 query。参数和方案可通过 `settings/onSettingsChange` 由父组件保留。翻页按钮由父组件经 `axisExtra` 注入，文件分页不属于绘图模块。

## 来源与变更边界

生产来源：`apps/web/src/components/{DataTrendAnalysis,AxisPlot,FilterConfigPanel,trendSettings}`、`apps/web/src/{api/data,hooks/dataQueries,types/index}`、`apps/api/src/TSExpert_api/services/data_service.py::filtered_series`、`packages/TSExpert_tcn/src/TSExpert_tcn/filtering.py`。

绘图和滤波参数行为沿用原实现；删除了资产数据库依赖、模型 legacy 平滑入口，原始曲线和比较曲线统一走独立 DataFrame 接口；方案存储改为 localStorage，数据缓存改为可重新请求。未携带真实数据、模型或生成的图片。

## 本次验证

使用源项目现有依赖完成 TypeScript 检查和 Vite 生产构建；浏览器端实测了默认文件选择、时钟/日期/数值/类别四种时间轴、4000 点保峰抽样、滤波对比、图例显隐与采样率预填。Python 侧覆盖抽样极值保留、完整序列滤波后抽样一致性、非有限值处理、严格 JSON 序列化与元数据/原始曲线/滤波曲线 HTTP 检查。未在全新环境安装依赖。Plotly 完整包导致构建约 5.5 MB（gzip 约 1.68 MB），有体积提示。dist 和 Python 缓存为忽略的本地验证产物，不必复制到另一项目。

## 用单个地址打开构建结果

不能通过 file:// 打开源码 index.html。先 npm run build，再运行 python -m uvicorn backend.preview:app --host 127.0.0.1 --port 8765，然后访问 http://127.0.0.1:8765/ 。此方式同时提供前端与 API，不需要 Vite 开发服务。


## plane11 大工况和 whole 预警回放

在项目根目录运行以下命令可重新生成 当前 whole 目录内各航次的工况、逐事件明细、预期区间、等复核量对照及跨航次趋势。默认按原图十种工况检测，输出位于 `analysis/plane11/whole十工况检测`，原始 CSV 只读。启动绘图服务后选择 whole 文件夹。曲线默认显示原有的全程工况和顶部转速带，也可单独切换高度或转速图层。选择“异常检测 · 十种工况”后，可从原始曲线定位事件和打开报告。

```powershell
D:/venvs/TSExpert-draw/Scripts/python.exe analysis/plane11/whole预警回放.py
```

十工况检测使用全程工况标签，跨工况的秒和清单外片段不评分。启动前低位和高转速分别建参照。由于若干标签使用整段观测，检测时间按航后回放解释。使用 `--scheme five` 可重现原五类逐秒预警。

回放器针对该系列 16 Hz 时钟数据，按文件起点累计完整秒。预期区间从对应秒的最后一个样本起可用，尾部不足一秒的数据保留在原始曲线上。默认十工况实验让每轮与其余全部航次对照，包含第 31 轮；所有航次共同校准持续时间和幅度倍率。跨航次趋势另行用当时可用的历史参照计算偏差，至少需要三个可比航次以及两个此前有效偏差才能累积提示。详细口径见输出中的回放说明。

需要恢复固定分组评估时，可通过 `--manifest 路径` 传入经核实的 UTF-8 CSV，列为 `run,trajectory,role`。角色为“参照”“校准”“回放”。同一基础轨迹只允许出现在一组，参照组内每条轨迹取最早航次一票。加入 `device,epoch,order`（设备、维修或重置批次、时间顺序）可计算设备内累积和。同一设备同一工况和通道至少需要两个有效校准航次。默认将 whole 视作同一设备，第 33 轮起重新累计，沿用冻结的校准基准。加入 `injection_s,failure_s` 可计算事件相对注入和失效判据的时间差，单位均为距记录开始的秒数。异常与故障的关联仍需日志确认。

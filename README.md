# 病理切片标注与空间蛋白细胞分析

Spatial Protein and Cell Analysis · 0.3.0 · Python / PySide6

本仓库提供桌面软件的课程展示快照。src 包含原工程 188 个应用源码文件。入口为 src/spatial_protein_app/app.py。课程展示选取下列四个模块，其他开发中的功能以实际程序为准。

| 说明书章节 | 操作与结果 |
| --- | --- |
| 一　软件基础功能 | 打开全切片，缩放、漫游、切换荧光通道及图层，查看比例尺 |
| 二　标注与绘图 | 绘制和管理感兴趣区域，查看几何量，标记点位，生成组织芯片网格 |
| 五　空间蛋白联合分析 | 表达强度图、多标记聚类和细胞群双向距离分析 |
| 六　空间邻域分析 | 最近邻、局部密度、点模式、邻域关系、边界分带和共定位 |

## Windows 启动

下载 [main 分支 ZIP](https://github.com/egg119/spatial-cell-lab/archive/refs/heads/main.zip) 并解压，进入包含 pyproject.toml 的目录。使用 64 位 Python 3.11 或 3.12，在 PowerShell 中执行以下命令。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m spatial_protein_app.app
```

若使用 Python 3.12，请把首行的 -3.11 改为 -3.12。首次安装需要联网获取依赖。可选大图和分割组件见 pyproject.toml 的 wsi-large-raster 和 wsi-segmentation。

## 操作与数据

1. 启动后打开有权使用的 SVS、MRXS 或 TIFF 切片。MRXS 需要保留同名数据目录。用滚轮缩放，切换通道并绘制区域，查看标注列表。确认像素尺寸后再读取物理量。
2. 空间分析使用单细胞表。将细胞编号、样本编号、横纵坐标、类别及蛋白表达列映射到相应字段，核实坐标单位。边界分析还需同一坐标系下的组织及区域轮廓。
3. 分析函数见 src/spatial_protein_app/analysis，绘图见 visualization，桌面交互见 ui，切片读写见 wsi。部分算法通过 Python 接口调用。课程报告列出了所用配置。

仓库不含真实病理图像、细胞表、区域轮廓、模型权重、内部工程记录或开发测试数据。可启动并检查程序，复现特定样本数值需要相同的授权输入。保留原应用源码，打包配置去掉了内部缓存路径及测试插件。

## 使用范围

仅供科研教学展示，不用于临床诊断。源代码公开可读，权利保留，具体范围见 LICENSE。第三方依赖说明见 THIRD_PARTY_NOTICES.md 和 DEPENDENCY_LICENSES.md。

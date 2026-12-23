"""Explicit production Method registry; no implicit expansion of legacy modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BatchMethod:
    task_id: str
    module_id: str
    method_id: str
    name: str


METHODS = (
    BatchMethod("protein_expression", "protein_expression", "expression", "5.1 蛋白表达可视化"),
    BatchMethod("kmeans", "kmeans", "neighborhood_clustering", "5.2 空间聚类分析"),
    BatchMethod("interaction_network", "interaction_network", "adjacency", "6.4 细胞相互作用网络"),
    BatchMethod("colocalization.connections", "colocalization", "connections", "5.3 细胞连接与 k-hop 邻接"),
    BatchMethod("colocalization.grid", "colocalization", "grid", "5.3 网格共现分析"),
    BatchMethod("nearest_neighbor", "nearest_neighbor", "nearest", "6.1 最近邻距离统计"),
    BatchMethod("cell_density", "cell_density", "kde", "6.2 细胞密度热图"),
    BatchMethod("point_pattern.ripley", "point_pattern", "ripley", "6.3 Ripley's K(r)"),
    BatchMethod("point_pattern.cpcf", "point_pattern", "cpcf", "6.3 CPCF g(r)"),
    BatchMethod("point_pattern.local", "point_pattern", "local_pair_mixing", "6.3 局部空间关联图"),
    BatchMethod("tumor_immune_boundary", "tumor_immune_boundary", "boundary", "6.5 肿瘤-免疫边界分析"),
    BatchMethod("spatial_colocalization", "spatial_colocalization", "enrichment", "6.6 空间共定位指数"),
)
METHOD_BY_ID = {method.task_id: method for method in METHODS}
TASK_NAMES = {method.task_id: method.name for method in METHODS}
LEGACY_DEFAULTS = {"colocalization": "colocalization.connections", "point_pattern": "point_pattern.ripley"}
PRESET_NOTE = "旧套餐兼容：5.3 → 细胞连接与 k-hop；6.3 → Ripley's K。网格/CPCF/局部关联需单独勾选，不自动扩展。"

# UI workflows contain only explicit, already executable Method IDs. The legacy
# PRESETS in batch_analysis remains unchanged for historical configurations.
WORKFLOW_PRESETS = {
    "空间分布概览": ("protein_expression", "cell_density"),
    "细胞邻近与连接": ("nearest_neighbor", "colocalization.connections"),
    "多尺度空间关联": ("colocalization.grid", "point_pattern.ripley", "point_pattern.cpcf", "point_pattern.local"),
    "邻域聚类与网络": ("kmeans", "interaction_network"),
    "肿瘤免疫与 ECM": ("tumor_immune_boundary", "spatial_colocalization"),
    "自定义分析": (),
}
WORKFLOW_DESCRIPTIONS = {
    "空间分布概览": "蛋白表达空间图 + 各细胞类型 KDE 密度图；表达量与细胞密度是不同指标。",
    "细胞邻近与连接": "A→B 最近邻距离 + 细胞连接 / k-hop；物理距离与图跳数分别统计。",
    "多尺度空间关联": "网格共现 + Ripley's K + CPCF g(r) + 局部空间关联；请分别设置细胞类型与分析尺度。",
    "邻域聚类与网络": "先运行 5.2 邻域聚类，再由 6.4 复用同一次有效 Result，不重新拟合。",
    "肿瘤免疫与 ECM": "肿瘤边界与 ECM 区域共定位；需相应区域标注，6.6 细胞 / 蛋白分支在参数设置中选择。",
    "自定义分析": "自由选择已实现 Method；每项独立设置参数。6.4 所需的有效 5.2 前置会显示在执行计划中。",
}


def migrate_legacy_selection(keys: tuple[str, ...]) -> tuple[tuple[str, ...], str]:
    """Return an explicit migration preview; callers must display the notice."""
    migrated = tuple(dict.fromkeys(LEGACY_DEFAULTS.get(key, key) for key in keys))
    if any(key not in METHOD_BY_ID for key in migrated):
        raise ValueError("未知批量任务，不能静默忽略。")
    return migrated, PRESET_NOTE if migrated != keys else ""

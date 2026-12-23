"""The single source of truth for the built-in #13 menu."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QWidgetAction

from spatial_protein_app.ui.wsi_chrome import icon
from spatial_protein_app.wsi.extensions import Plugin, PluginRegistry, PluginStatus


def builtin_plugins(window):
    registry = PluginRegistry()
    for plugin_id,title,icon_key,category,tooltip,callback in (
        ('spatial-analysis','空间蛋白与邻域分析（第五、六模块）','histogram','analysis',
         '打开已启用的 14 张分析卡片。',window.open_analysis),
        ('layer-manager','多图层叠加管理','list','visualization','展开或收起右侧图层管理。',window.toggle_layer_manager),
        ('brain-atlas','脑图谱配准','target','visualization','内置 Allen 鼠脑图谱配准或导入外部参考模板。',
         window.open_brain_atlas),
        ('pixel-probe','像素与通道强度探针','target','utility','读取当前像素坐标和强度。',window.show_probe),
        ('slide-converter','切片格式转换器','slide','utility','本地流式转换，不改写输入。',window.choose_conversion),
        ('marker-counter','单点计数标注','target','annotation','手动增删微米点位、分组统计与空间分析。',window.toggle_markers),
        ('tma-grid','TMA 芯片分割','grid','annotation','自动识别组织芯、微调阵列、批量生成标注与逐芯汇总。',window.open_tma),
        ('cell-segmentation','细胞 / 核智能分割','polygon','analysis','传统分水岭、InstanSeg 与间隙 ECM 估算。',
         window.open_segmentation),
    ):
        registry.register(Plugin(plugin_id,title,'已启用',icon_key,category,PluginStatus.ACTIVE,tooltip,callback))
    for plugin_id,title,phase,icon_key,category,tooltip in (
        ('phenotyping','空间表型与 IHC/IF 评分','第四','histogram','analysis','计划支持表型、H-score、Allred 及 TLS。'),
        ('image-enhancement','可视化增强','第七','rainbow','visualization','计划支持 Gradient Map、DDIC 及 3D 曲面。'),
    ):
        registry.register(Plugin(plugin_id,title,f'{phase}阶段预留',icon_key,category,PluginStatus.RESERVED,tooltip))
    return registry


def render_plugins(menu,registry,notice):
    menu.setToolTipsVisible(True)
    menu.setStyleSheet(
        'QMenu{background:#23272e;color:#edf2fa;border:1px solid #5a6473;padding:4px;}'
        'QMenu::item{padding:5px 22px 5px 9px;} QMenu::item:selected{background:#3c5e85;}'
        'QMenu::separator{background:#435062;height:1px;margin:4px 6px;}'
    )
    actions = {}
    groups = (
        ('分析','analysis'), ('标注','annotation'), ('显示','visualization'), ('工具','utility'),
    )
    for status in (PluginStatus.ACTIVE,PluginStatus.RESERVED):
        if status == PluginStatus.RESERVED:
            menu.addSeparator()
        header = QWidgetAction(menu)
        text = '已启用' if status == PluginStatus.ACTIVE else '后续阶段 · 不执行分析'
        caption = QLabel(text,menu)
        caption.setStyleSheet('QLabel{color:#a9bbd2;font-size:11px;padding:3px 9px;}')
        header.setDefaultWidget(caption)
        header.setEnabled(False)
        menu.addAction(header)
        for group,category in groups:
            for plugin in registry.plugins(category):
                if plugin.status != status:
                    continue
                info = '' if status == PluginStatus.ACTIVE else f'  ·  {plugin.phase_label}'
                action = menu.addAction(icon(plugin.icon_key),f'{group}  |  {plugin.title}{info}')
                action.setData(plugin.plugin_id)
                action.setObjectName(f'plugin-{plugin.plugin_id}')
                action.setToolTip(f'{plugin.phase_label}：{plugin.tooltip}')
                action.setMenuRole(action.MenuRole.NoRole)
                action.setIconVisibleInMenu(True)
                action.triggered.connect(lambda _=False,p=plugin.plugin_id:registry.launch(p,notice))
                actions[plugin.plugin_id] = action
    menu.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
    return actions

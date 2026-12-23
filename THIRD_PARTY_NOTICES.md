# Third-party notices

## External source code

No third-party source code has been copied, translated, or incorporated in this repository.

- QuPath: not incorporated. QuPath is GPLv3; this project will only target compatible file formats and independently implement general algorithms.
- CytoMAP: no source code or MATLAB GUI has been copied, translated, or incorporated. Phase 2A independently implements Euclidean nearest-target distance and fixed-radius counts with NumPy/SciPy. CytoMAP release branch `1.4.22`, commit `a7d2a78aba91bec581909171b7df4959e27f0411`, was inspected only to document compatibility behavior in `CytoMAP/Analysis.m`: XYZ Euclidean distance; conditional removal of every zero-distance target when the source belongs to target; zero removal before local-density counting; and inclusive boundary (`distance <= radius`). Phase 2B independently implements the general, published concepts of cell-centered and raster/grid-centered neighborhoods. The point-pattern milestone independently uses SciPy cKDTree; CytoMAP `Ripley_Distribution_Analysis.m` is referenced only for external numerical definitions. The Region Interaction Network uses the supplied workflow description and directional matrix only as an external validation reference; its batch SOM, Davies–Bouldin selection, full-grid radius-neighbor calculation, directional normalization, graph data, tests, and PySide6 UI are independently written. CytoMAP is MIT licensed, Copyright (c) 2019 Caleb Stoltzfus. The upstream repository and license remain at https://github.com/DrStoltzfus/CytoMAP.

## Dependencies

Dependency packages, licenses, use, distribution status, and commercial-use notes are tracked in [DEPENDENCY_LICENSES.md](DEPENDENCY_LICENSES.md) and `third_party/dependency_manifest.json`.

NetworkX is used through its public Python API for graph construction and deterministic spring-layout visualization. It is distributed under the BSD 3-Clause License; no NetworkX source is copied into this repository.

Shapely is used through its public Python API to parse, merge, and validate GeoJSON Polygon/MultiPolygon region annotations. It is distributed under the BSD 3-Clause License; no Shapely source is copied into this repository.

PySide6/Qt is used through dynamically loaded Python bindings only. Commercial Windows packaging is blocked pending the LGPL checklist in `docs/qt_lgpl_distribution.md`.

Phase 1 uses OpenSlide and its Python binding through public APIs (LGPL-2.1), and tifffile/imagecodecs (BSD-3-Clause) plus Zarr (MIT). No library source is copied into the repository. The development wheels are not bundled in this change. OpenSlide Windows binary notices and corresponding source requirements are documented at https://openslide.org/docs/windows/; also retain all resolved codec and transitive-wheel notices before any distribution. The package metadata audit does not replace that distribution review.

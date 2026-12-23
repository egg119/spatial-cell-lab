# Dependency and license register

This register is an engineering inventory, not legal advice. Versions are constrained in `pyproject.toml`; release builds must record resolved versions and run an automated license scan.

| Package | Version constraint | License | Purpose | Distributed with installer? | Commercial-use note |
| --- | --- | --- | --- | --- | --- |
| Python | 3.11.x target | PSF License | Runtime | TBD | Generally compatible; review bundled distribution. |
| NumPy | >=1.26,<2.5 | BSD-3-Clause | Array calculations | TBD | Generally compatible. |
| pandas | >=2.2,<3 | BSD-3-Clause | Tables and Excel/CSV import | TBD | Generally compatible. |
| openpyxl | >=3.1,<4 | MIT | `.xlsx`/`.xlsm` workbook reading | TBD | Generally compatible. |
| xlrd | >=2.0,<3 | BSD-3-Clause | Legacy `.xls` workbook reading | TBD | Generally compatible; only used for `.xls`. |
| SciPy | >=1.12,<2 | BSD-3-Clause | cKDTree spatial queries, Gaussian display smoothing, Pearson statistics, and Hungarian label alignment | TBD | Generally compatible. |
| scikit-learn | >=1.4,<2 | BSD-3-Clause | K-means, scaling, silhouette, and Davies–Bouldin evaluation | TBD | Generally compatible. |
| Matplotlib | >=3.8,<4 | PSF-based | Reproducible scientific plots | TBD | Generally compatible. |
| NetworkX | >=3.2,<4 | BSD-3-Clause | Region interaction graph construction and deterministic spring layout | TBD | Generally compatible; retain BSD notice when distributed. |
| Shapely | >=2.0,<3 | BSD-3-Clause | GeoJSON Polygon/MultiPolygon parsing, merging, and bounds validation | TBD | Generally compatible; retain BSD notice when distributed. |
| PySide6 / Qt | >=6.7,<7 | LGPL-3.0-or-GPL-3.0 | Dynamic desktop GUI | Yes, future | Use only LGPL-compatible modules; dynamically ship DLLs and include required LGPL materials. |
| openslide-python | 1.4.7 | LGPL-2.1-only and bundled permissive notices | Read-only WSI binding | Not bundled in this phase | Review LGPL notices and corresponding sources before distribution. |
| openslide-bin | 4.0.1.2 | LGPL-2.1 plus component-specific terms | Dynamically loaded Windows OpenSlide wheel | Not bundled in this phase | Retain wheel's full component notices and corresponding sources; resolve dual license options explicitly. |
| tifffile | 2025.10.16 | BSD-3-Clause | TIFF indexing and streaming OME-TIFF writer | Not bundled in this phase | Keep notices. |
| imagecodecs | 2025.8.2 | BSD-3-Clause plus component-specific notices | TIFF tile decoding and ZSTD/LZW | Not bundled in this phase | Review wheel's compiled components, not only Python metadata, before frozen distribution. |
| zarr | 3.1.3 | MIT | Lazy TIFF chunk indexing | Not bundled in this phase | Review Numcodecs and transitive CRC32C wheel (LGPL-2.1-or-later). |
| pyvips (optional extra) | >=3.1,<4 | MIT | Sequential conversion for oversized PNG/JPEG; base install unchanged | No | Review optional CFFI transitive packages when preparing a release. |
| pyvips-binary (optional extra) | Resolved by pyvips | LGPL-3.0-or-later, with component notices | Dynamically loaded libvips Windows wheel | No | Local QA used 8.18.7; retain component notices and assess source and replaceability requirements before redistribution. |
| pytest (dev) | >=8,<9 | MIT | Tests | No | Development-only. |
| Ruff (dev) | >=0.6,<1 | MIT | Linting | No | Development-only. |
| mypy (dev) | >=1.10,<2 | MIT | Static typing | No | Development-only. |
| types-openpyxl (dev) | >=3.1.5 | Apache-2.0 | Type stubs | No | Development-only. |
| pandas-stubs (dev) | >=2.2 | BSD-3-Clause | Type stubs | No | Development-only. |
| pip-licenses (dev) | >=5,<6 | MIT | CI dependency license inventory | No | Development-only. |
| pytest-qt (dev) | >=4.4,<5 | MIT | Headless GUI tests | No | Development-only. |

Future PySide6/Qt distribution must use dynamic Qt DLLs and include LGPL notices, source-access information, and replacement-compatible packaging. Do not add Qt modules until their license suitability has been verified.

## Summary

| label | foreground | median thickness (voxels) | max thickness | thickness/diameter | empty slices | components |
|---|---|---|---|---|---|---|
| tomo11 | 0.0220 | 21.2 | 29.1 | 0.21 | 0.00 | 239 |
| tomo15 | 0.0172 | 12.8 | 19.0 | 0.19 | 0.00 | 31 |
| tomo2-0720 | 0.0137 | 14.4 | 20.0 | 0.21 | 0.00 | 48 |
| tomo2-0726 | 0.0455 | 17.7 | 23.0 | 0.17 | 0.00 | 73 |
| tomo3-0720 | 0.0305 | 9.1 | 19.4 | 0.34 | 0.00 | 20 |
| tomo4-0720-01 | 0.0249 | 11.0 | 17.5 | 0.29 | 0.00 | 26 |
| tomo4-0720-bin2 | 0.0401 | 12.8 | 20.7 | 0.17 | 0.00 | 15 |

# Label QA

Voxel size: taken from each header, else from the manifest / `--voxel-size 8.28,8.28,8.28`.

## tomo11

| metric | value |
|---|---|
| shape (z,y,x) | (224, 1947, 2044) |
| voxel size (Å) | (8.28, 8.28, 8.28) |
| foreground fraction | 0.0220 |
| empty slices | 0 / 224 |
| shell thickness (median) | 21.2 voxels ≈ 175 Å |
| shell thickness (max) | 29.1 voxels |
| thickness / diameter | 0.21 (≈1 means solid, not a shell) |
| thickness EDT stride | 2 |

| material | name | voxels | components |
|---|---|---|---|
| 1 | - | 19651992 | 239 |

## tomo15

| metric | value |
|---|---|
| shape (z,y,x) | (158, 1048, 1328) |
| voxel size (Å) | (8.28, 8.28, 8.28) |
| foreground fraction | 0.0172 |
| empty slices | 0 / 158 |
| shell thickness (median) | 12.8 voxels ≈ 106 Å |
| shell thickness (max) | 19.0 voxels |
| thickness / diameter | 0.19 (≈1 means solid, not a shell) |
| thickness EDT stride | 1 |

| material | name | voxels | components |
|---|---|---|---|
| 1 | - | 3773573 | 31 |

## tomo2-0720

| metric | value |
|---|---|
| shape (z,y,x) | (198, 1165, 1471) |
| voxel size (Å) | (8.28, 8.28, 8.28) |
| foreground fraction | 0.0137 |
| empty slices | 0 / 198 |
| shell thickness (median) | 14.4 voxels ≈ 119 Å |
| shell thickness (max) | 20.0 voxels |
| thickness / diameter | 0.21 (≈1 means solid, not a shell) |
| thickness EDT stride | 2 |

| material | name | voxels | components |
|---|---|---|---|
| 1 | - | 4656182 | 48 |

## tomo2-0726

| metric | value |
|---|---|
| shape (z,y,x) | (182, 954, 1690) |
| voxel size (Å) | (8.28, 8.28, 8.28) |
| foreground fraction | 0.0455 |
| empty slices | 0 / 182 |
| shell thickness (median) | 17.7 voxels ≈ 146 Å |
| shell thickness (max) | 23.0 voxels |
| thickness / diameter | 0.17 (≈1 means solid, not a shell) |
| thickness EDT stride | 2 |

| material | name | voxels | components |
|---|---|---|---|
| 1 | - | 13361977 | 73 |

## tomo3-0720

| metric | value |
|---|---|
| shape (z,y,x) | (164, 668, 1371) |
| voxel size (Å) | (8.28, 8.28, 8.28) |
| foreground fraction | 0.0305 |
| empty slices | 0 / 164 |
| shell thickness (median) | 9.1 voxels ≈ 76 Å |
| shell thickness (max) | 19.4 voxels |
| thickness / diameter | 0.34 (≈1 means solid, not a shell) |
| thickness EDT stride | 1 |

| material | name | voxels | components |
|---|---|---|---|
| 1 | - | 4586700 | 20 |

## tomo4-0720-01

| metric | value |
|---|---|
| shape (z,y,x) | (168, 826, 1072) |
| voxel size (Å) | (8.28, 8.28, 8.28) |
| foreground fraction | 0.0249 |
| empty slices | 0 / 168 |
| shell thickness (median) | 11.0 voxels ≈ 91 Å |
| shell thickness (max) | 17.5 voxels |
| thickness / diameter | 0.29 (≈1 means solid, not a shell) |
| thickness EDT stride | 1 |

| material | name | voxels | components |
|---|---|---|---|
| 1 | - | 3699159 | 26 |

## tomo4-0720-bin2

| metric | value |
|---|---|
| shape (z,y,x) | (177, 757, 866) |
| voxel size (Å) | (8.28, 8.28, 8.28) |
| foreground fraction | 0.0401 |
| empty slices | 0 / 177 |
| shell thickness (median) | 12.8 voxels ≈ 106 Å |
| shell thickness (max) | 20.7 voxels |
| thickness / diameter | 0.17 (≈1 means solid, not a shell) |
| thickness EDT stride | 1 |

| material | name | voxels | components |
|---|---|---|---|
| 1 | - | 4649070 | 15 |

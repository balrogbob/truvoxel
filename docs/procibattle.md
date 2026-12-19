# Procibattle content in TruVoxel

Procibattle (https://github.com/balrogbob/Procibattle) is licensed under the Procibattle License,
version 1.0 (Procibattle commit 3c363a1). A copy is in `docs/PROCIBATTLE-LICENSE.txt`. That license
names TruVoxel as a "Licensor Platform" alongside Andopy. Under its section 4, games and other
programs made with TruVoxel ("TruVoxel Products") may use the Procibattle Assets, and the Software
as bundled with TruVoxel, royalty-free and commercially. There is no Revenue Threshold. The limits
of section 5 still apply: no asset packs, no thin wrappers or exporters that hand out the Assets,
no offering Procibattle generation to others, and no circumvention. Sections 6 and 7 also apply.

## Procibattle files in this repository

- `tests/data/content/`: test assets that Procibattle generated with `tools/procibattle_assets.py`.
- `src/content/voxelize.cpp` / `voxelize.hpp`: the mesh voxelizer. Its surface sampling and
  colour rules are a C++ port of Procibattle's `procibattle/voxel.py`, changed in TruVoxel: the
  fill is a winding-number fill of closed components, generation is per window, and normals are
  stored.
- `tools/procibattle_assets.py`: drives Procibattle to regenerate the test assets.

Everything else in TruVoxel is TruVoxel's own code and is not covered by the Procibattle License.
If it is not clear whether a use is allowed, ask the Licensor (https://github.com/balrogbob).

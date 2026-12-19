"""Regenerate TruVoxel's M13 test assets (tests/data/content) with Procibattle.

    pip install numpy
    git clone https://github.com/balrogbob/Procibattle
    python tools/procibattle_assets.py /path/to/Procibattle tests/data/content

Every asset is deterministic (seed 0), so the files only change when Procibattle does.
Procibattle Software and Assets are used under the Procibattle License (TruVoxel is a
Licensor Platform there; see docs/procibattle.md).
Atlases use 32-pixel tiles to keep the files small.
"""
import os
import sys


def main(src, out):
    sys.path.insert(0, src)
    from procibattle import gltf, pngio, registry, texgen, voxel

    os.makedirs(out, exist_ok=True)

    def atlas(asset):
        img = texgen.atlas_image(tile=32, layout=asset.layout)
        return img, pngio.encode_png(img)

    a = registry.get("construction/machine")
    m = a.build("excavator", 0)
    _, png = atlas(a)
    gltf.export(m, os.path.join(out, "excavator.glb"), texture_png=png, clips=a.clips("excavator", 0))

    a = registry.get("city/car")
    m = a.build("sedan", 0)
    img, png = atlas(a)
    gltf.export(m, os.path.join(out, "car_sedan.glb"), texture_png=png)
    voxel.write_vox(voxel.voxelize(m, img, vpm=16, fill="thin"), os.path.join(out, "car_sedan_16.vox"))

    a = registry.get("forest/tree")
    m = a.build("oak", 0)
    _, png = atlas(a)
    with open(os.path.join(out, "atlas_wilds.png"), "wb") as f:
        f.write(png)
    gltf.export(m, os.path.join(out, "tree_oak.glb"), texture_uri="atlas_wilds.png")  # external image

    a = registry.get("city/building")
    m = a.build(a.variants[0], 0)
    _, png = atlas(a)
    gltf.export(m, os.path.join(out, "building_%s.glb" % a.variants[0]), texture_png=png)

    a = registry.get("roads/street_light")
    m = a.build(a.variants[0], 0)
    _, png = atlas(a)
    gltf.export(m, os.path.join(out, "street_light.glb"), texture_png=png)  # emissive lamp


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])

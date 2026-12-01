# Renderer templates

StoryForge ships **no binary scene templates**: no `.blend` files, image textures, fonts, sounds or
downloaded models. Every shot starts from Blender's factory-startup scene (`--factory-startup`), which
`renderer/scripts/render_project.py` clears before it builds the shot from code:

| Element | Built by | How |
|---|---|---|
| Sets and props | `sf_blender/environments.py`, `sf_blender/props.py` | Beveled boxes with procedural voxel-noise materials |
| Characters | `sf_blender/characters.py`, `sf_blender/animation.py` | Blocky humanoids, separate face pieces, keyframed clips |
| Lighting and grade | `sf_blender/lighting.py` | Key/fill/rim lights, procedural sky, volumetrics, color management |
| Camera | `sf_blender/cameras.py` | Per-frame keyed path from the planner's start/end transforms |
| Supernatural overlays | `sf_blender/overlays.py` | Extruded text in Blender's bundled font, voxel pixel-art icons, cube particles |
| Render settings | `sf_blender/render_settings.py` | Eevee, resolution, samples, motion blur, PNG output |

All materials are node-based and procedural, so no texture can go missing and no magenta (missing
image) surfaces can appear. The render report lists any object without a material in
`missing_materials`, and QA treats a non-empty list as a failure.

This directory stays in the repository so a future engine adapter (for example a declared-only
`RobloxRenderer`) has a documented place for its own engine-side templates. Any template added here
must be original work created inside this repository.

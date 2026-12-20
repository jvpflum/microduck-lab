"""Runs inside Blender (started by hub.py): the open .blend file to USD, as close to its render as USD can carry."""
import bpy, sys
out = sys.argv[sys.argv.index('--') + 1]
cam = bpy.context.scene.camera


def fog(ob):  # only a volume, no surface: USD would turn the box of mist into a solid wall around the scene
    def vol(m):
        n = m and m.node_tree and m.node_tree.get_output_node('ALL')
        return bool(n and n.inputs['Volume'].is_linked and not n.inputs['Surface'].is_linked)
    mats = [s.material for s in ob.material_slots]
    return bool(mats) and all(vol(m) for m in mats)


for ob in bpy.context.scene.objects:
    if ob.type != 'CAMERA' and (ob.hide_render or fog(ob)):  # also what Blender itself leaves out of a render
        print('left out', ob.name)
        ob.hide_viewport = ob.hide_render = True  # the exporter goes by the render setting


# USD carries plain values and image textures, not Blender's procedural nodes. Left alone, those come out as raw mask data
# in false colours, so give each such input its typical value: noise counts as 0.5 and the nodes after it are worked out.
def typical(sock, outer=(), depth=0):
    if not sock.is_linked or depth > 60:
        v = getattr(sock, 'default_value', 0.5)
        return tuple(v)[:3] if hasattr(v, '__len__') else (float(v),) * 3
    link = sock.links[0]
    n, out, t = link.from_node, link.from_socket, link.from_node.bl_idname
    def up(i):
        k = (n.as_pointer(), i, tuple(g.as_pointer() for g in outer))
        if k not in memo:
            memo[k] = typical([x for x in n.inputs if x.enabled][i], outer, depth + 1)
        return memo[k]
    if t == 'NodeReroute':
        return up(0)
    if t in ('ShaderNodeRGB', 'ShaderNodeValue'):
        v = out.default_value
        return tuple(v)[:3] if hasattr(v, '__len__') else (float(v),) * 3
    if t == 'ShaderNodeValToRGB':
        f = sum(up(0)) / 3
        c = [n.color_ramp.evaluate(min(1, max(0, f + d)))[:3] for d in (-0.15, 0, 0.15)]
        return tuple(sum(x) / 3 for x in zip(*c))
    if t in ('ShaderNodeMixRGB', 'ShaderNodeMix'):
        f, a, b = min(1, max(0, sum(up(0)) / 3)), up(1), up(2)
        mode = getattr(n, 'blend_type', 'MIX') if t == 'ShaderNodeMixRGB' or n.data_type == 'RGBA' else 'MIX'
        if mode == 'MULTIPLY':
            b = tuple(x * y for x, y in zip(a, b))
        elif mode == 'ADD':
            b = tuple(x + y for x, y in zip(a, b))
        elif mode != 'MIX':
            return a
        return tuple(x + (y - x) * f for x, y in zip(a, b))
    if t == 'ShaderNodeMath':
        a = up(0)[0]
        b = up(1)[0] if len([x for x in n.inputs if x.enabled]) > 1 else 0.0
        o = n.operation
        v = {'ADD': a + b, 'SUBTRACT': a - b, 'MULTIPLY': a * b, 'DIVIDE': a / b if b else 0.0, 'MINIMUM': min(a, b),
             'MAXIMUM': max(a, b), 'POWER': max(a, 0.0) ** b if a > 0 else 0.0}.get(o, a)
        if o == 'MULTIPLY_ADD':
            v = a * b + up(2)[0]
        return (min(1.0, max(0.0, v)) if n.use_clamp else v,) * 3
    if t == 'ShaderNodeMapRange' and n.data_type == 'FLOAT':
        x, a, b, c, d = (up(i)[0] for i in range(5))
        k = (x - a) / (b - a) if b != a else 0.0
        return (c + (min(1.0, max(0.0, k)) if n.clamp else k) * (d - c),) * 3
    if t == 'ShaderNodeAmbientOcclusion':
        return up(0) if out.name == 'Color' else (1.0,) * 3
    if t == 'ShaderNodeGroup' and n.node_tree:
        g = next((x for x in n.node_tree.nodes if x.bl_idname == 'NodeGroupOutput' and x.is_active_output), None)
        s = g and g.inputs.get(out.name)
        return typical(s, outer + (n,), depth + 1) if s else (0.5,) * 3
    if t == 'NodeGroupInput' and outer and outer[-1].inputs.get(out.name):
        return typical(outer[-1].inputs[out.name], outer[:-1], depth + 1)
    if out.type == 'RGBA' and n.inputs.get('Color') and not t.startswith('ShaderNodeTex'):
        return typical(n.inputs['Color'], outer, depth + 1)  # hue, gamma and the like
    return (0.5,) * 3


def picture(sock, seen):
    """The first image texture that feeds this input, however many nodes sit in between."""
    for l in sock.links:
        n = l.from_node
        if n.bl_idname == 'ShaderNodeTexImage':
            return n if n.image else None
        if n.as_pointer() not in seen:
            seen.add(n.as_pointer())
            for i in n.inputs:
                p = picture(i, seen)
                if p:
                    return p
    return None


memo = {}
for m in {s.material for ob in bpy.context.scene.objects for s in ob.material_slots if s.material}:
    if not m.node_tree or m.library:
        continue
    for n in [x for x in m.node_tree.nodes if x.bl_idname == 'ShaderNodeBsdfPrincipled']:
        for name in ('Base Color', 'Metallic', 'Roughness', 'Emission Color', 'Emission Strength', 'Alpha'):
            i = n.inputs.get(name)
            if not i or not i.is_linked or i.links[0].from_node.bl_idname == 'ShaderNodeTexImage':
                continue
            try:
                pic = picture(i, set())
                if pic and name in ('Base Color', 'Emission Color'):
                    m.node_tree.links.new(pic.outputs['Color'], i)  # keeps the picture, loses the tint
                elif not pic:
                    v = typical(i)
                    m.node_tree.links.remove(i.links[0])
                    i.default_value = (*(max(0.0, x) for x in v), 1.0) if i.type == 'RGBA' else max(0.0, v[0])
                    print('flattened', m.name, name, [round(x, 3) for x in v])
            except Exception as e:
                print('material', m.name, name, e)
bpy.context.view_layer.update()
kw = dict(filepath=out, export_materials=True, generate_preview_surface=True, export_textures=True,
          relative_paths=True, export_animation=False, selected_objects_only=False, visible_objects_only=True)
while True:
    try:
        bpy.ops.wm.usd_export(**kw); break
    except TypeError as e:  # option names move between Blender versions: drop the one it doesn't know
        bad = [k for k in kw if k != 'filepath' and k in str(e)]
        if not bad: raise
        kw.pop(bad[0])
try:  # USD has no "active camera"; leave a note where Omniverse keeps it, so the viewer starts on that shot
    from pxr import Tf, Usd, UsdGeom
    s = Usd.Stage.Open(out)
    note = {'blenderExposure': float(bpy.context.scene.view_settings.exposure)}
    for p in s.Traverse():
        if cam and p.IsA(UsdGeom.Camera) and Tf.MakeValidIdentifier(cam.name) in (p.GetName(), p.GetParent().GetName()):
            note['cameraSettings'] = {'boundCamera': str(p.GetPath())}
            break
    s.GetRootLayer().customLayerData = note
    s.GetRootLayer().Save()
except Exception as e:
    print('no start camera:', e)
print('USD_EXPORT_OK', out)

#!/usr/bin/env python3
# usage: make_dense_spheres.py OUT_PREFIX GRID SUBDIVISIONS  (e.g. build/scratch/spheres 20 6)
# Dense test scene: an N x N grid of instanced, displaced icospheres (81,920 triangles each).
import json, struct, sys, math
import numpy as np
out = sys.argv[1]; n = int(sys.argv[2]); subdiv = int(sys.argv[3])
t = (1 + 5 ** 0.5) / 2
v = [(-1,t,0),(1,t,0),(-1,-t,0),(1,-t,0),(0,-1,t),(0,1,t),(0,-1,-t),(0,1,-t),(t,0,-1),(t,0,1),(-t,0,-1),(-t,0,1)]
f = [(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
     (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)]
verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
for _ in range(subdiv):
    cache = {}; nf = []
    def mid(a, b):
        k = (min(a, b), max(a, b))
        if k not in cache:
            m = verts[a] + verts[b]; verts.append(m / np.linalg.norm(m)); cache[k] = len(verts) - 1
        return cache[k]
    for a, b, c in f:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    f = nf
P = np.array(verts, np.float32)
bump = 1 + 0.06 * np.sin(9 * P[:, 0]) * np.sin(11 * P[:, 1]) * np.sin(7 * P[:, 2] + 1)
P = (P * bump[:, None]).astype(np.float32)
I = np.array(f, np.uint32).reshape(-1)
pos = P.tobytes(); idx = I.tobytes()
open(out + '.bin', 'wb').write(pos + idx)
nodes = []
for i in range(n):
    for j in range(n):
        nodes.append({"mesh": 0, "translation": [(i - n / 2) * 3.0, 1.2, (j - n / 2) * 3.0]})
gltf = {
  "asset": {"version": "2.0"},
  "scene": 0, "scenes": [{"nodes": list(range(len(nodes) + 1))}],
  "nodes": nodes + [{"mesh": 1}],
  "buffers": [{"uri": out.split('/')[-1] + '.bin', "byteLength": len(pos) + len(idx) + 72}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos), "target": 34962},
                  {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx), "target": 34963},
                  {"buffer": 0, "byteOffset": len(pos) + len(idx), "byteLength": 48, "target": 34962},
                  {"buffer": 0, "byteOffset": len(pos) + len(idx) + 48, "byteLength": 24, "target": 34963}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(P), "type": "VEC3",
                 "min": P.min(0).tolist(), "max": P.max(0).tolist()},
                {"bufferView": 1, "componentType": 5125, "count": len(I), "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC3",
                 "min": [-200, 0, -200], "max": [200, 0, 200]},
                {"bufferView": 3, "componentType": 5125, "count": 6, "type": "SCALAR"}],
  "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.55, 0.35, 1], "metallicFactor": 0, "roughnessFactor": 0.6}},
                {"pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1], "metallicFactor": 0, "roughnessFactor": 0.9}}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]},
             {"primitives": [{"attributes": {"POSITION": 2}, "indices": 3, "material": 1}]}],
}
ground = np.array([[-200,0,-200],[200,0,-200],[200,0,200],[-200,0,200]], np.float32).tobytes()
gi = np.array([0,2,1,0,3,2], np.uint32).tobytes()
with open(out + '.bin', 'ab') as fh: fh.write(ground + gi)
json.dump(gltf, open(out + '.gltf', 'w'))
print(len(nodes), 'spheres x', len(I) // 3, 'triangles =', len(nodes) * len(I) // 3)

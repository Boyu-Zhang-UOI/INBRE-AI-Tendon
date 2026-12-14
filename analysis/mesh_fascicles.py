"""Rebuild the fascicle surfaces from a point cloud, optionally leaving structures out (manuscript Figures 1F and 3A).

Usage:
  python analysis/mesh_fascicles.py <Point3DReconstruction.ply> <out.ply> [--exclude 23,28,29] \
      [--trim 0] [--um-per-slice 9]

Uses the same meshing as stage 8 of scripts/run_pipeline.py (one Poisson surface per
blob_id, depth 9, normals estimated over three processed slices) and writes the
same PLY layout as Mesh3DReconstruction.ply, including the blob_id of every vertex.
Colours follow blob_id exactly as in the pipeline, so leaving structures out does not
change the colours of the rest.
--exclude takes the blob ids to leave out (for the example scan, the non-tendon
structures 23, 28 and 29, as in analysis/morphometrics.py). --trim removes the
Poisson vertices below that density percentile, like MESH_TRIM_PERCENTILE in the
pipeline; the default 0 keeps every surface closed.
"""
import argparse

import numpy as np
import open3d as o3d
import plotly.express as px

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("ply")
ap.add_argument("out")
ap.add_argument("--exclude", default="", help="comma-separated blob ids to leave out, e.g. 23,28,29")
ap.add_argument("--trim", type=float, default=0.0, help="density percentile to trim (0 = no trimming)")
ap.add_argument("--um-per-slice", type=float, default=9.0)
args = ap.parse_args()
exclude = {int(x) for x in args.exclude.split(",") if x.strip()}

with open(args.ply) as f:
    n_header = 0
    for line in f:
        n_header += 1
        if line.strip() == "end_header":
            break
points = np.loadtxt(args.ply, skiprows=n_header, dtype=np.float32)
z_step_slices = int(round(np.median(np.diff(np.unique(np.round(points[:, 2] / args.um_per_slice))))))
print(f"{len(points)} points, frameSkip {z_step_slices}, trim {args.trim}, leaving out {sorted(exclude)}", flush=True)

_palette = px.colors.qualitative.Plotly


def blob_color(idx):
    hx = _palette[idx % len(_palette)].lstrip("#")
    return [int(hx[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


all_v, all_t, all_c, all_b, off = [], [], [], [], 0
for blob_id in np.unique(points[:, 3]).astype(int):
    bp = points[points[:, 3] == blob_id][:, :3]
    if blob_id in exclude or len(bp) < 4:
        continue
    try:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(bp)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=args.um_per_slice * z_step_slices * 3, max_nn=30))   # 3 processed slices deep
        pcd.orient_normals_consistent_tangent_plane(k=15)
        mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
        dens = np.asarray(dens)
        if args.trim > 0:
            mesh.remove_vertices_by_mask(dens < np.percentile(dens, args.trim))
    except Exception as e:
        print(f"blob {blob_id} skipped: {type(e).__name__}")
        continue
    if len(mesh.vertices) == 0:
        continue
    v = np.asarray(mesh.vertices)
    all_v.append(v)
    all_t.append(np.asarray(mesh.triangles) + off)
    all_c.append(np.tile(blob_color(blob_id), (len(v), 1)))
    all_b.append(np.full(len(v), blob_id))
    off += len(v)

n_surfaces = len(all_v)
all_v, all_t, all_c, all_b = np.vstack(all_v), np.vstack(all_t), np.vstack(all_c), np.concatenate(all_b)
with open(args.out, "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(all_v)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty int blob_id\n"
            f"element face {len(all_t)}\nproperty list uchar int vertex_indices\nend_header\n")
    for v, c, b in zip(all_v, all_c, all_b):
        f.write(f"{v[0]} {v[1]} {v[2]} {int(c[0]*255)} {int(c[1]*255)} {int(c[2]*255)} {b}\n")
    for t in all_t:
        f.write(f"3 {t[0]} {t[1]} {t[2]}\n")
print(f"mesh: {n_surfaces} surfaces, {len(all_v)} vertices, {len(all_t)} faces")

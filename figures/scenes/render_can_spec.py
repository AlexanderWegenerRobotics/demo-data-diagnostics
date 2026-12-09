import numpy as np
import robosuite as suite
from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
from PIL import Image, ImageDraw, ImageFont

H, W = 1800, 2400
env = suite.make("PickPlaceCan", robots="Panda", has_renderer=False, has_offscreen_renderer=True,
                 use_camera_obs=True, camera_names=["birdview"], camera_heights=H, camera_widths=W, ignore_done=True)
obs = env.reset()
img = Image.fromarray(obs["birdview_image"][::-1].astype(np.uint8)).convert("RGBA")
z = env.sim.data.body_xpos[env.obj_body_id["Can"]][2]
M = get_camera_transform_matrix(env.sim, "birdview", H, W)


def proj(pts):
    p = project_points_from_world_to_camera(np.array(pts, dtype=float), M, H, W)
    return [(float(c), float(r)) for r, c in p]


x0, x1, y0, y1, ym = -0.02, 0.22, -0.42, -0.08, -0.260
spec = proj([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
gap = proj([[x0, y0, z], [x1, y0, z], [x1, ym, z], [x0, ym, z]])
cov = proj([[x0, ym, z], [x1, ym, z], [x1, y1, z], [x0, y1, z]])
med = proj([[x0, ym, z], [x1, ym, z]])

ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
d = ImageDraw.Draw(ov)
d.polygon(gap, fill=(230, 120, 40, 95))
d.polygon(cov, fill=(60, 120, 220, 80))
img = Image.alpha_composite(img, ov)
d = ImageDraw.Draw(img)
d.line(spec + [spec[0]], fill=(20, 20, 20, 255), width=6)
(ax, ay), (bx, by) = med
n = 14
for i in range(n):
    if i % 2 == 0:
        t0, t1 = i / n, (i + 1) / n
        d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=(20, 20, 20, 255), width=6)

xs = [p[0] for p in spec]
ys = [p[1] for p in spec]
pad = 330
box = (int(min(xs) - pad), int(min(ys) - pad), int(max(xs) + pad), int(max(ys) + pad))
img = img.crop(box).convert("RGB")
img.save("can_spec_topdown.png")
print(box, spec, med)
env.close()

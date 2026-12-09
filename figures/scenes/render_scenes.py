import sys
import numpy as np
import robosuite as suite
from PIL import Image

out = sys.argv[1]
for env_name, tag in [("PickPlaceCan", "can"), ("NutAssemblySquare", "square")]:
    env = suite.make(env_name, robots="Panda", has_renderer=False, has_offscreen_renderer=True,
                     use_camera_obs=True, camera_names=["agentview", "frontview", "birdview"],
                     camera_heights=900, camera_widths=1200, ignore_done=True)
    obs = env.reset()
    for cam in ["agentview", "frontview", "birdview"]:
        img = obs[f"{cam}_image"][::-1]
        Image.fromarray(img.astype(np.uint8)).save(f"{out}/{tag}_{cam}.png")
    env.close()
print("ok")

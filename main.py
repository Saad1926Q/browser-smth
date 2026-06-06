import time

import gymnasium
import miniwob
import numpy as np
from miniwob.action import ActionTypes

gymnasium.register_envs(miniwob)

env = gymnasium.make("miniwob/drag-cube-v1", render_mode="human")

try:
    observation, info = env.reset()

    mouse_down = env.unwrapped.create_action(
        ActionTypes.MOUSEDOWN_COORDS, coords=np.array([50, 60])
    )

    mouse_up = env.unwrapped.create_action(
        ActionTypes.MOUSEUP_COORDS, coords=np.array([80, 30])
    )

    observation, reward, terminated, truncated, info = env.step(mouse_down)
    observation, reward, terminated, truncated, info = env.step(mouse_down)

    print(reward)  # Should be around 0.8 since 2 seconds has passed.

    time.sleep(2)
finally:
    env.close()

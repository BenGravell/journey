"""Exercise all directed starts and validate the exported adjacency table."""

import json

import numpy as np
from journey_gym.env import JourneyEnv, atlas


def audit():
    info, data = atlas()
    count = info["edges"]
    edges = data[: count * info["stride"]].reshape(count, -1)
    links = data[edges.size : edges.size + info["links"]].astype(int)
    origins = np.repeat(np.arange(count), edges[:, 10].astype(int))
    if (
        len(links) != info["links"]
        or np.any(edges[:, 4] <= 0)
        or not np.array_equal(edges[origins, 12], edges[links, 11])
        or np.any(edges[origins, 11] == edges[links, 12])
    ):
        raise ValueError("Invalid directed graph")
    with JourneyEnv() as env:
        action = np.zeros(10, np.float32)
        for i in range(count):
            obs, config = env.reset(seed=i + 11, options=dict(start=i))
            after, reward, *_ = env.step(action)
            if (
                config["start"] != i
                or not np.isfinite(reward)
                or not all(np.isfinite(a).all() for a in (obs, after, env.frame))
            ):
                raise ValueError(f"Bad state on edge {i}")
    return dict(**info, started=count, dead_ends=int(np.sum(edges[:, 10] == 0)))


if __name__ == "__main__":
    print(json.dumps(audit()))

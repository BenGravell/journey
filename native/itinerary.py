"""Shortest legal paths between directed atlas edges, in metres."""

import argparse
import heapq
import json
from pathlib import Path

from journey_gym.env import JourneyEnv, atlas
from stable_baselines3 import PPO


def shortest(start, goal):
    meta, data = atlas()
    n = meta["edges"]
    if not (0 <= start < n and 0 <= goal < n):
        raise ValueError("Invalid edge")
    edges = data[: n * meta["stride"]].reshape(n, -1)
    links = data[edges.size :]
    previous = {start: None}
    costs = {start: 0}
    queue = [(0, start)]
    while queue:
        cost, i = heapq.heappop(queue)
        if i == goal:
            path = []
            while i is not None:
                path.append(i)
                i = previous[i]
            return path[::-1]
        if cost > costs[i]:
            continue
        first, count = map(int, edges[i, 9:11])
        for j in links[first : first + count]:
            j = int(j)
            candidate = cost + edges[j, 4]
            if j not in costs or candidate < costs[j]:
                previous[j] = i
                costs[j] = candidate
                heapq.heappush(queue, (candidate, j))
    raise ValueError("No legal directed path")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=int)
    parser.add_argument("goal", type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--vehicle", choices=["car", "van"], default="car")
    parser.add_argument("--horizon", type=int, default=12000)
    args = parser.parse_args()
    route = shortest(args.start, args.goal)
    model = PPO.load(args.model, device="cpu") if args.model else None
    with JourneyEnv(record=True) as env:
        obs, _ = env.reset(
            seed=args.seed, options=dict(route=route, horizon=args.horizon, vehicle=args.vehicle)
        )
        while True:
            action = model.predict(obs, deterministic=True)[0] if model else [0] * 10
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        args.out.write_text(json.dumps(env.recording()))
        print(info)


if __name__ == "__main__":
    main()

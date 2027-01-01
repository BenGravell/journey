import assert from 'node:assert/strict';
import test from 'node:test';
import { startMission, stepMission } from 'journey';
import { sampleRate } from 'journey/motion';

// Kinegami 204f907, seed 23. Include a junction start as well as the opening.
for (const [leg, first, last] of [
  [0, [1.700268439695888, 17.00799071029704, 8, 578], [20.705931724696125, 17.660624411434874, 8, 576]],
  [2, [2031.2078012888142, 8.768207885634526, 7, 167], [2041.1712380779427, 9.21153988918075, 7, 378]],
]) {
  test(`matches original Stockholm expert at leg ${leg}`, () => {
    let state = startMission(leg, 'stockholm', undefined, 23);
    assert.equal(state.time, 0);
    for (let tick = 1; tick <= 12; tick++) {
      state = stepMission(state);
      assert.equal(state.collision, false);
      assert.ok(Math.abs(state.time - tick / sampleRate) < 1e-10);
      if (tick !== 1 && tick !== 12) continue;
      const [distance, speed, actors, paths] = tick === 1 ? first : last;
      assert.ok(Math.abs(state.distance - distance) < 1e-6);
      assert.ok(Math.abs(state.ego.speed - speed) < 1e-6);
      assert.equal(state.traffic.length, actors);
      assert.equal(state.plan.paths.length, paths);
    }
  });
}

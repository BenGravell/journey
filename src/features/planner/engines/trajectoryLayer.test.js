import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Container } from 'pixi.js';
import { createTrajectoryLayer } from './trajectoryLayer.js';

test('one live mesh preserves path order, repeated endpoints and visibility', () => {
  const world = new Container();
  const layer = createTrajectoryLayer(world);
  const a = { offset: 6, safetyFeasible: true };
  const b = { offset: 0, safetyFeasible: false };
  const plan = {
    paths: [a, b],
    stride: 6,
    coordinates: new Float64Array([0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 2, 1]),
    colors: new Map([
      [a, 'rgb(1, 2, 3)'],
      [b, 'rgb(4, 5, 6)'],
    ]),
  };
  const all = { candidates: true, infeasible: true };
  layer.draw(plan, all, 1);
  assert.equal(world.children.length, 1);
  const [mesh] = world.children;
  assert.deepEqual([...mesh.texture.source.resource], [1, 2, 3, 255, 4, 5, 6, 255]);
  const { indices, positions } = mesh.geometry;
  assert.equal(indices.length, 24);
  assert.ok(indices.slice(0, 12).every((i) => i < 6));
  assert.ok(indices.slice(12).every((i) => i >= 6));
  assert.ok(positions.every(Number.isFinite));
  assert.ok(Math.abs(positions[1] - 1.05) < 1e-6);
  assert.deepEqual(positions.slice(-4), positions.slice(-8, -4));
  world.scale.set(12);
  world.rotation = 0.5;
  layer.draw(plan, all, 0.5);
  assert.equal(mesh.geometry.positions, positions);
  assert.equal(mesh.alpha, 0.225);
  layer.draw(plan, { infeasible: true }, 1);
  assert.equal(mesh.geometry.indices.length, 12);
  assert.equal(mesh.texture.source.resource[0], 4);
  layer.draw(plan, {}, 1);
  assert.equal(mesh.visible, false);
  layer.draw(plan, all, 1);
  assert.equal(mesh.visible, true);
  layer.dispose();
  assert.equal(world.children.length, 0);
});

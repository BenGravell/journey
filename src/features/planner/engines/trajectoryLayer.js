import { BufferImageSource, Color, Mesh, MeshGeometry, Texture } from 'pixi.js';

// One strip per path, two vertices per point. The tangent through adjacent
// samples keeps both edges continuous, including repeated finish points.
export function writeStrip(out, start, xy, offset, stride) {
  const end = offset + stride - 2;
  let nx = 0,
    ny = 0;
  for (let i = offset; i <= end; i += 2) {
    const prev = Math.max(offset, i - 2),
      next = Math.min(end, i + 2);
    const dx = xy[next] - xy[prev],
      dy = xy[next + 1] - xy[prev + 1];
    const squared = dx * dx + dy * dy;
    if (squared > 0) {
      const k = 0.05 / Math.sqrt(squared);
      nx = -dy * k;
      ny = dx * k;
    }
    out[start++] = xy[i] + nx;
    out[start++] = xy[i + 1] + ny;
    out[start++] = xy[i] - nx;
    out[start++] = xy[i + 1] - ny;
  }
}

// UVs select a single palette texel per path. Camera motion only updates
// Pixi's world transform, so the GPU draws every segment at the current zoom.
function allocate(world, count, stride) {
  const capacity = 2 ** Math.ceil(Math.log2(count));
  const positions = new Float32Array(capacity * stride * 2);
  const uvs = new Float32Array(positions.length);
  const indices = new Uint32Array(capacity * (stride - 2) * 3);
  const pixels = new Uint8Array(capacity * 4);
  let index = 0;
  for (let p = 0; p < capacity; p++) {
    for (let i = 0; i < stride; i++) {
      const v = p * stride + i;
      uvs[v * 2] = (p + 0.5) / capacity;
      uvs[v * 2 + 1] = 0.5;
      if (i % 2 || i === stride - 2) continue;
      indices.set([v, v + 1, v + 2, v + 2, v + 1, v + 3], index);
      index += 6;
    }
  }
  const source = new BufferImageSource({
    resource: pixels,
    width: capacity,
    height: 1,
    format: 'rgba8unorm',
    scaleMode: 'nearest',
  });
  const geometry = new MeshGeometry({ positions, uvs, indices, shrinkBuffersToFit: false });
  geometry.batchMode = 'no-batch';
  const mesh = world.addChild(new Mesh({ geometry, texture: new Texture({ source }) }));
  const color = new Color();
  return {
    mesh,
    stride,
    capacity,
    upload(plan, visibility) {
      let n = 0;
      for (const path of plan.paths) {
        if (!(path.safetyFeasible ? visibility.candidates : visibility.infeasible)) continue;
        writeStrip(positions, n * stride * 2, plan.coordinates, path.offset, stride);
        const rgb = color.setValue(plan.colors.get(path)).toNumber();
        pixels[4 * n] = rgb >>> 16;
        pixels[4 * n + 1] = rgb >>> 8;
        pixels[4 * n + 2] = rgb;
        pixels[4 * n + 3] = 255;
        n++;
      }
      if (n) {
        geometry.positions = positions.subarray(0, n * stride * 2);
        geometry.indices = indices.subarray(0, n * (stride - 2) * 3);
        source.update();
      }
      mesh.visible = n > 0;
    },
    dispose() {
      mesh.destroy({ texture: true, textureSource: true });
      geometry.destroy(true);
    },
  };
}

export function createTrajectoryLayer(world) {
  let batch, previous, mask;
  return {
    draw(plan, visibility, detail) {
      const layers = (visibility.candidates ? 1 : 0) | (visibility.infeasible ? 2 : 0);
      if (!detail || !layers || !plan?.paths.length) {
        if (batch) batch.mesh.visible = false;
        previous = undefined;
        return;
      }
      if (previous !== plan || mask !== layers) {
        if (!batch || plan.paths.length > batch.capacity || plan.stride !== batch.stride) {
          batch?.dispose();
          batch = allocate(world, plan.paths.length, plan.stride);
        }
        batch.upload(plan, visibility);
        previous = plan;
        mask = layers;
      }
      batch.mesh.alpha = 0.45 * detail;
    },
    dispose() {
      batch?.dispose();
    },
  };
}

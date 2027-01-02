import { clipMap, createScene } from './scene.js';

// The foreground canvas handles gestures and the live simulation overlays.
export function createMap(surface, onReady, onError) {
  const host = document.createElement('section');
  host.setAttribute('aria-hidden', 'true');
  Object.assign(host.style, { position: 'absolute', inset: '0', pointerEvents: 'none' });
  surface.before(host);
  const parent = surface.parentElement;
  const background = parent.style.backgroundColor;
  const scene = createScene();
  let renderer;
  let disposed = false;
  import('./pixi.js')
    .then(({ createRenderer }) => createRenderer(host))
    .then((engine) => {
      if (disposed) return engine.dispose();
      renderer = engine;
      surface.dataset.renderer = 'pixi';
      onReady();
    })
    .catch((error) => {
      if (disposed) return;
      console.error('Map renderer failed to initialize', error);
      host.remove();
      onError(
        new Error('Couldn’t load the map. Check that WebGL is available and reload the page.'),
      );
    });

  return {
    draw(camera, road, visibility, detail, colors, plan) {
      parent.style.backgroundColor = colors.panel;
      clipMap(host, camera);
      renderer.draw(scene(camera, road, visibility, detail, colors), plan, visibility, detail);
    },
    dispose() {
      disposed = true;
      renderer?.dispose();
      host.remove();
      parent.style.backgroundColor = background;
      delete surface.dataset.renderer;
    },
  };
}

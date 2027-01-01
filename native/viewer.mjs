import { readFileSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
const root = new URL('../', import.meta.url);
const read = (name) => readFileSync(new URL(name, root));
const pack = (name) => gzipSync(read('build/native/stockholm.' + name)).toString('base64');
const html = read('native/replay.html')
  .toString()
  .replace('/*REFERENCE*/', () => read('native/reference.mjs').toString())
  .replace('/*GRAPH*/', () => read('build/native/stockholm.json').toString())
  .replace('/*POLICY*/', () => read('tests/legendre-policy.json').toString())
  .replace('GRAPH_BYTES', () => pack('bin'))
  .replace('WASM_BYTES', () => pack('wasm'));
writeFileSync(new URL('build/native/replay.html', root), html);

import { readFileSync as read } from 'node:fs';
import { verify } from './reference.mjs';
const dir = 'build/native/stockholm.';
const meta = JSON.parse(read(dir + 'json')),
  data = new Float64Array(read(dir + 'bin').buffer);
const {
  instance: { exports: wasm },
} = await WebAssembly.instantiate(read(dir + 'wasm'), {
  env: { fmin: Math.min, fmax: Math.max },
});
new Float64Array(wasm.memory.buffer, wasm.data(), data.length).set(data);
const files = process.argv.slice(2);
if (!files.length) files.push('tests/legendre-policy.json');
for (const f of files) {
  try {
    verify(meta, data, JSON.parse(read(f)), wasm);
  } catch (error) {
    throw new Error(f, { cause: error });
  }
}
console.log('Verified ' + files.length + ' Stockholm recordings');

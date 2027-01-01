import { existsSync } from 'node:fs';
import { createInterface } from 'node:readline';

const packaged = new URL('./engine/episode.js', import.meta.url);
const { createSimulation, replay } = await import(
  existsSync(packaged) ? packaged.href : new URL('../src/episode.js', import.meta.url).href
);

const worlds = new Map();
let vocabulary;
function execute({ slot, op, config, id, log }) {
  if (op === 'replay') return replay(log);
  let sim = worlds.get(slot);
  if (op === 'record') return sim.recording();
  let result;
  if (op === 'reset') {
    if (!sim) {
      sim = createSimulation(config);
      worlds.set(slot, sim);
    } else sim.reset(config);
    result = { observation: sim.observe() };
  } else if (op === 'step') {
    result = sim.step(id);
  } else throw new Error('Unknown operation');
  return { ...result, mask: sim.actionMask(vocabulary) };
}

// One line per batch, one independent episode per slot. Reserve stdout for replies.
for await (const line of createInterface({ input: process.stdin })) {
  try {
    const request = JSON.parse(line);
    if (request.vocabulary) vocabulary = request.vocabulary;
    const results = request.commands.map(execute);
    process.stdout.write(JSON.stringify({ results }) + '\n');
  } catch (error) {
    process.stdout.write(JSON.stringify({ error: error.message }) + '\n');
  }
}

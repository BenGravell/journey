import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import { city, cityBounds, cityCrossings, streetWidth } from '../src/features/planner/cityMap.js';
import corners from '../src/features/planner/atlas/city/corners.json' with { type: 'json' };

// Contiguous edge records followed by legal successor indices. Node identity,
// not geometric intersection, determines connectivity across bridges.
const edges = city.graph.flat();
const index = new Map(edges.map((edge, i) => [edge, i]));
const banned = new Set(corners.blocked.map((turn) => turn.join()));
const crossings = new Set(cityCrossings.map(([x, y]) => [x, y].join()));
const sectors = Array.from({ length: 8 }, () => []);
const table = [],
  links = [];
const limits = {
  motorway: 25,
  motorway_link: 17,
  primary: 17,
  secondary: 14,
  service: 6,
  living_street: 5,
};
const stride = 14;
for (const [id, { from, to, street, length }] of edges.entries()) {
  const [x, y] = city.nodes[from],
    [u, v] = city.nodes[to];
  const outgoing = city.graph[to].filter(
    (e) => e.to !== from && !banned.has([from, to, e.to].join()),
  );
  const lanes = Math.min(
    3,
    street.oneWay
      ? (street.lanes ?? (street.kind === 'motorway' ? 3 : 1))
      : Math.max(1, Math.floor((street.lanes ?? 2) / 2)),
  );
  const crossing = Number(crossings.has([u, v].join()));
  const junction = Number(new Set(city.graph[to].map((e) => e.to)).size > 2 || outgoing.length > 1);
  const sector =
    Math.floor(((Math.atan2(y - cityBounds.y, x - cityBounds.x) + Math.PI) * 4) / Math.PI) % 8;
  if (length > 12 && outgoing.length && Math.hypot(x - cityBounds.x, y - cityBounds.y) > 2500)
    sectors[sector].push(id);
  table.push(
    x,
    y,
    (u - x) / length,
    (v - y) / length,
    length,
    limits[street.kind] ?? 11,
    lanes,
    crossing,
    junction,
    links.length,
    outgoing.length,
    from,
    to,
    sector,
  );
  for (const e of outgoing) links.push(index.get(e));
}
if (
  table.length !== edges.length * stride ||
  table.some((v) => !Number.isFinite(v)) ||
  sectors.some((s) => !s.length)
)
  throw Error('Invalid map');
const widths = edges.map(({ street }) => streetWidth(street) * (street.oneWay ? 1 : -1));
if (widths.some((x) => !Number.isFinite(x) || Math.abs(x) < 1.8)) throw Error('Invalid road width');
const data = Buffer.from(new Float64Array(table.concat(links, widths)).buffer);
const meta = {
  nodes: city.nodes.length,
  ways: city.streets.length,
  edges: edges.length,
  stride,
  links: links.length,
  bounds: cityBounds,

  hash: createHash('sha256').update(data).digest('hex'),
  held: sectors.map((s) => s[Math.floor(s.length / 2)]),
};
const dir = process.argv[2];
writeFileSync(dir + '/stockholm.bin', data);
writeFileSync(dir + '/stockholm.json', JSON.stringify(meta));
writeFileSync(
  dir + '/graph.h',
  '#define EDGES ' +
    edges.length +
    '\n#define STRIDE ' +
    stride +
    '\n#define VALUES ' +
    (table.length + links.length + edges.length) +
    '\nstatic const int held[]={' +
    meta.held +
    '};\n',
);

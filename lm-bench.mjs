
import { createMemory } from 'longmemory';
import { readFileSync } from 'fs';
const corpus = JSON.parse(readFileSync('/home/gontommuhammad/projects/memory-eval/corpus.json','utf8'));
const queries = JSON.parse(readFileSync('/home/gontommuhammad/projects/memory-eval/queries.json','utf8'));
const m = await createMemory();
const t0 = Date.now();
for (const c of corpus) await m.ingest({user_id:'eval', text: c.text});
const ingest_s = (Date.now()-t0)/1000;
const rows = [];
for (const q of queries) {
  const t = Date.now();
  const r = await m.recall({text: q.q, mode: 'associative'});
  const lat = Date.now()-t;
  const items = (r.items||[]).map(it => it.node?.content?.raw || '');
  rows.push({q: q.q, items, lat_ms: lat});
}
console.log(JSON.stringify({ingest_s, rows}));
await m.close();

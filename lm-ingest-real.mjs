
import { createMemory } from 'longmemory';
import { readFileSync } from 'fs';
const rows = readFileSync('/home/gontommuhammad/projects/memory-eval/real-corpus.jsonl','utf8').split('\n')
  .filter(l => l.trim()).map(l => JSON.parse(l));
const m = await createMemory({ store: 'sqlite', db_path: '/home/gontommuhammad/projects/memory-eval/longmemory-real.db' });
const t0 = Date.now();
let fails = 0;
for (const r of rows) {
  try {
    await m.ingest({ user_id: 'optmem-real', text: r.text,
                     metadata: { optmem_id: r.id, ts: r.ts } });
  } catch (e) { fails++; }
}
console.log(JSON.stringify({ ingested: rows.length - fails, fails,
                              ingest_s: (Date.now()-t0)/1000 }));
await m.close();

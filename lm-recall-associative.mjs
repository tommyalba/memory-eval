
import { createMemory } from 'longmemory';
import { readFileSync, writeFileSync } from 'fs';
const queries = JSON.parse(readFileSync('/home/gontommuhammad/projects/memory-eval/real-corpus-queries.json','utf8'));
const corpus = readFileSync('/home/gontommuhammad/projects/memory-eval/real-corpus.jsonl','utf8')
  .split('\n').filter(l=>l.trim()).map(l=>JSON.parse(l));
const text2id = Object.fromEntries(corpus.map(c=>[c.text, c.id]));
const m = await createMemory({ store:'sqlite', db_path:'/home/gontommuhammad/projects/memory-eval/longmemory-real.db' });
const out = {};
for (const q of queries) {
  const r = await m.recall({ text: q.q, mode: 'associative' });
  out[q.id] = (r.items||[]).map(it => {
    const raw = it.node?.content?.raw || '';
    return text2id[raw] ?? it.node?.content?.metadata?.optmem_id ?? -1;
  }).filter(x => x >= 0);
}
writeFileSync('/home/gontommuhammad/projects/memory-eval/lm-associative-hits.json', JSON.stringify(out));
await m.close();

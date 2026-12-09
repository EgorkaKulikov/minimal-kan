// Reconstruct the exact archived pilot input files, without the chat archive.
import {readFileSync,mkdirSync,writeFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {join} from "node:path";
function reconstructPilot(csv,original,corrected){
  const splits=["train","validation","test"];
  const rows=csv.trim().split(/\r?\n/).map(l=>l.split(",").map(x=>Number(x.trim()))).filter(r=>r.length===9&&r.every(Number.isFinite));
  if(rows.length!==1030)throw Error("expected 1030 numeric rows");
  const order=splits.flatMap(s=>original.indices[s]);
  if(order.length!==283||new Set(order).size!==283)throw Error("invalid original pilot ordering");
  const out={};
  for(const s of splits){
    const keep=new Set(corrected.indices[s]);
    const ids=order.filter(i=>keep.has(i));
    if(ids.length!==keep.size||ids.length!==corrected.counts[s])throw Error("invalid corrected split "+s);
    out[s+".csv"]=ids.map(i=>rows[i].join(",")).join("\n")+"\n";
  }
  return out;
}
const [csv,out,...extra]=process.argv.slice(2);
if(!csv||!out||extra.length)throw Error("usage: node prepare_pilot.mjs CONCRETE.csv OUT_DIR");
const read=p=>JSON.parse(readFileSync(new URL(p,import.meta.url),"utf8"));
const data=reconstructPilot(readFileSync(csv,"utf8"),read("../reference/mirror_concrete.json"),read("../reference/concrete_groups_tol1.json"));
const expected=read("./pilot/pilot_720001/splits.json").sources;
const hashes={};for(const [name,s] of Object.entries(data)){hashes[name]=createHash("sha256").update(s).digest("hex");if(hashes[name]!==expected[name])throw Error("historical input hash mismatch: "+name)}
mkdirSync(out,{recursive:false});
for(const [name,s] of Object.entries(data))writeFileSync(join(out,name),s,{flag:"wx"});
console.log(JSON.stringify(hashes,null,2));

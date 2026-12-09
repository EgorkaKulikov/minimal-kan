// Recompute every reported aggregate; optionally compare all fresh/replayed outer metrics.
// Only runtime and numerical QR-discrepancy values may differ (audit tolerance still enforced).
function verifyReserve(records, summary, replay) {
  const fail = msg => {throw new Error(msg)};
  const assert = (ok,msg) => {if(!ok)fail(msg)};
  const same = (a,b,msg) => assert(JSON.stringify(a)===JSON.stringify(b),msg);
  const close = (a,b,msg) => {
    if(a===null||b===null){same(a,b,msg);return}
    assert(Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=1e-8+1e-9*Math.abs(b),`${msg}: ${a} vs ${b}`)
  };
  const key = r => [r.dataset,r.n,r.kind,r.transform,r.arm,r.fold].join("/");
  const med = a => [...a].sort((x,y)=>x-y)[Math.floor(a.length/2)];
  const rows=records.flatMap(r=>r.evaluated.flat());
  const byKey=new Map(rows.map(r=>[key(r),r]));
  assert(rows.length===300&&byKey.size===300&&summary.count===300,"expected 300 unique evaluations");
  same(records.map(r=>r.dataset).sort(),["ccpp","concrete"],"datasets");
  for(const r of records){same(r.seal,"ab6d553eaf1cfeeaee4f2aaaa1daab48d0f998a4","historical selection seal")}
  const arms=["b2","common","independent","trig_common","trig_grid","trig_refined"];
  const groups=new Set();let checked=0;
  const maxQR=Math.max(...rows.map(r=>r.qr_delta));
  close(maxQR,summary.max_qr_delta,"maximum QR discrepancy");
  assert(maxQR<2e-6,"QR audit tolerance");
  const table=[];
  for(const g of summary.groups){
    const cell=[g.dataset,g.n,g.kind,g.transform].join("/");
    assert(!groups.has(cell),"duplicate cell "+cell);groups.add(cell);
    same(Object.keys(g.arms).sort(),[...arms].sort(),"arms "+cell);
    const rmse={},pooled={};
    for(const arm of arms){
      const a=[0,1,2,3,4].map(f=>byKey.get(cell+"/"+arm+"/"+f));
      assert(a.every(Boolean),"missing row "+cell+"/"+arm);checked+=a.length;
      const d=g.dataset==="concrete"?8:4, count=g.dataset==="concrete"?704:7178;
      assert(a.every(r=>r.stored===d*(g.n+2)&&r.gauge_dimension===r.stored-d+1&&r.spaces.length===d&&r.qr_delta<2e-6),"dimensions/audit "+cell+"/"+arm);
      same(a.reduce((s,r)=>s+r.test_count,0),count,"test count "+cell+"/"+arm);
      const ref=g.arms[arm];rmse[arm]=a.map(r=>r.rmse);
      pooled[arm]=Math.sqrt(a.reduce((s,r)=>s+r.test_count*r.rmse**2,0)/count);
      for(let f=0;f<5;f++)close(rmse[arm][f],ref.rmse[f],cell+"/"+arm+"/fold"+f);
      close(med(rmse[arm]),ref.median,"median "+cell+"/"+arm);
      close(pooled[arm],ref.pooled,"pooled "+cell+"/"+arm);
      close(med(a.map(r=>r.mae)),ref.median_mae,"MAE "+cell+"/"+arm);
      close(med(a.map(r=>r.r2)),ref.median_r2,"R2 "+cell+"/"+arm);
      same(a.map(r=>r.weight),ref.weights,"weights "+cell+"/"+arm);
      same(a.map(r=>r.spaces),ref.spaces,"spaces "+cell+"/"+arm);
      same(a.reduce((s,r)=>s+r.solves,0),ref.solves,"linear solves "+cell+"/"+arm);
    }
    for(const arm of arms.filter(a=>a!=="independent")){
      const p=rmse[arm].map((v,i)=>100*(v-rmse.independent[i])/v),ref=g.comparisons[arm];
      same([p.filter(v=>v>1e-8).length,p.filter(v=>Math.abs(v)<=1e-8).length,p.filter(v=>v< -1e-8).length],[ref.wins,ref.ties,ref.losses],"wins/ties/losses "+cell+"/"+arm);
      close(med(p),ref.paired_median,"paired median "+cell+"/"+arm);
      close(100*(1-pooled.independent/pooled[arm]),ref.pooled_improvement,"pooled gain "+cell+"/"+arm);
    }
    table.push({cell,medians:Object.fromEntries(arms.map(a=>[a,med(rmse[a])])),common_comparison:g.comparisons.common});
  }
  assert(groups.size===10&&checked===300,"expected ten cells and all 300 evaluations");
  if(replay){
    const fresh=new Map(replay.map(r=>[key(r),r]));
    assert(replay.length===300&&fresh.size===300,"replay requires 300 unique rows");
    for(const [k,r] of byKey){
      const f=fresh.get(k);assert(f,"missing replay "+k);
      for(const field of ["dataset","fold","n","kind","transform","arm","stored","gauge_dimension","weight","spaces","solves","shape_parameters","outside","test_count"])same(f[field],r[field],k+"/"+field);
      for(const field of ["rmse","mae","r2","cv","train","inside_rmse","outside_rmse"])close(f[field],r[field],k+"/"+field);
      assert(Number.isFinite(f.qr_delta)&&f.qr_delta<2e-6,"replay QR "+k);
    }
  }
  return {status:"passed",reference_evaluations:rows.length,cells:groups.size,replay_evaluations:replay?replay.length:0,max_reference_qr_delta:maxQR,table};
}
import {readFileSync} from "node:fs";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
const root=fileURLToPath(new URL("./reference/",import.meta.url));
const read=p=>JSON.parse(readFileSync(p,"utf8"));
const ds=["concrete","ccpp"], args=process.argv.slice(2);
if(args.length!==0&&(args.length!==2||args[0]!=="--results"))throw Error("usage: node verify_reserve.mjs [--results DIR]");
const records=ds.map(d=>read(join(root,d+"_reserve_results.json")));
const replay=args.length?ds.flatMap(d=>[0,1,2,3,4].flatMap(f=>read(join(args[1],d+"_"+f+".json")))):null;
console.log(JSON.stringify(verifyReserve(records,read(join(root,"reserve_summary.json")),replay),null,2));

// Exploratory mirror-only additive diagnostic, not the two-layer VarPro benchmark.
function pilot(csv,dataset) {
  const d=dataset==="ccpp"?4:8,keydim=dataset==="ccpp"?4:7;
  const rows=csv.trim().split(/\r?\n/).map(l=>l.split(",").map(x=>Number(x.trim()))).filter(r=>r.length===d+1&&r.every(Number.isFinite));
  if(rows.length!==(d===4?9568:1030)) throw Error("unexpected row count");
  const groups=new Map();rows.forEach((r,i)=>{const k=r.slice(0,keydim).join(",");if(!groups.has(k))groups.set(k,[]);groups.get(k).push(i)});
  let rng=620001;const rand=()=>{rng=(Math.imul(1664525,rng)+1013904223)>>>0;return rng/4294967296};
  const keys=[...groups.keys()].sort();for(let i=keys.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[keys[i],keys[j]]=[keys[j],keys[i]];}
  const m=Math.floor(keys.length*.25),a=Math.floor(m*.6),b=Math.floor(m*.8),indices=k=>k.flatMap(s=>groups.get(s));
  const tr=indices(keys.slice(0,a)),va=indices(keys.slice(a,b)),te=indices(keys.slice(b,m)),reserved=indices(keys.slice(m));
  if(new Set([...tr,...va,...te,...reserved]).size!==rows.length)throw Error("partition");
  const lo=Array.from({length:d},(_,j)=>Math.min(...tr.map(i=>rows[i][j]))),hi=lo.map((_,j)=>Math.max(...tr.map(i=>rows[i][j])));
  const mean=tr.reduce((s,i)=>s+rows[i][d],0)/tr.length,sd=Math.sqrt(tr.reduce((s,i)=>s+(rows[i][d]-mean)**2,0)/tr.length);
  const scale=i=>rows[i].slice(0,d).map((x,j)=>hi[j]===lo[j]?0:2*(x-lo[j])/(hi[j]-lo[j])-1);
  const names=["B","T2","T4","H1","H3"],weights=[1e-6,1e-3,1e-1];
  function run(N){
    const W=N+2,P=d*W,h=2/N;
    const K=(s,u)=>s===0?u*u:s===1?Math.sin(u)**2:s===2?Math.sin(2*u)**2:s===3?Math.sinh(u/2)**2:Math.sinh(1.5*u)**2;
    const basis=(x,s)=>{x=Math.max(-1,Math.min(1,x));const k=Math.min(N-1,Math.max(0,Math.floor((x+1)/h)));const u=Math.max(0,Math.min(h,x-(-1+k*h)));const l=K(s,h-u)/(2*K(s,h)),r=K(s,u)/(2*K(s,h));return [k,l,1-l-r,r]};
    const prep=ids=>ids.map(i=>scale(i).map(x=>names.map((_,s)=>basis(x,s))));
    const T=prep(tr),V=prep(va),Y=tr.map(i=>(rows[i][d]-mean)/sd),Yv=va.map(i=>(rows[i][d]-mean)/sd);
    function predict(x,sp,c){let p=0;for(let j=0;j<d;j++){const [k,l,m,r]=x[j][sp[j]],o=j*W+k;p+=l*c[o]+m*c[o+1]+r*c[o+2]}return p}
    function fit(sp,arm){
      const G=new Float64Array(P*P),z=new Float64Array(P),ix=new Int32Array(3*d),vals=new Float64Array(3*d);
      for(let i=0;i<T.length;i++){for(let j=0;j<d;j++){const e=T[i][j][sp[j]];for(let t=0;t<3;t++){ix[3*j+t]=j*W+e[0]+t;vals[3*j+t]=e[t+1]}}for(let j=0;j<ix.length;j++){z[ix[j]]+=vals[j]*Y[i];for(let k=0;k<=j;k++)G[ix[j]*P+ix[k]]+=vals[j]*vals[k]}}
      const opts=[];
      for(const w of weights){const L=new Float64Array(P*P);
        for(let i=0;i<P;i++)for(let j=0;j<=i;j++){let v=G[i*P+j]+(i===j?w*T.length:0);for(let k=0;k<j;k++)v-=L[i*P+k]*L[j*P+k];if(i===j){if(!(v>0))throw Error("non SPD");L[i*P+j]=Math.sqrt(v)}else L[i*P+j]=v/L[j*P+j]}
        const c=new Float64Array(P);
        for(let i=0;i<P;i++){let v=z[i];for(let j=0;j<i;j++)v-=L[i*P+j]*c[j];c[i]=v/L[i*P+i]}
        for(let i=P-1;i>=0;i--){let v=c[i];for(let j=i+1;j<P;j++)v-=L[j*P+i]*c[j];c[i]=v/L[i*P+i]}
        let residual=0;for(let i=0;i<P;i++){let r=w*T.length*c[i]-z[i];for(let j=0;j<P;j++)r+=G[Math.max(i,j)*P+Math.min(i,j)]*c[j];residual=Math.max(residual,Math.abs(r))}
        if(residual>1e-7*Math.max(1,T.length))throw Error("normal equation audit");
        const error=(X,y)=>Math.sqrt(X.reduce((s,x,i)=>s+(predict(x,sp,c)-y[i])**2,0)/X.length)*sd;
        opts.push({arm,spaces:sp.map(s=>names[s]),sp:sp.slice(),ridge:w,train_rmse:error(T,Y),validation_rmse:error(V,Yv),normal_eq_max:residual,coef:Array.from(c)})
      }return opts;
    }
    const t0=Date.now(),candidates=[],best=xs=>xs.reduce((a,b)=>a.validation_rmse<=b.validation_rmse?a:b);
    for(let s=0;s<names.length;s++)candidates.push(...fit(Array(d).fill(s),"common"));
    const b2=best(candidates.filter(x=>x.sp.every(s=>s===0))),common=best(candidates),trig=best(candidates.filter(x=>x.sp.every(s=>s===1)||x.sp.every(s=>s===2)));
    let inc=common;
    for(let j=0;j<d;j++){const old=inc,alts=[old];for(let s=0;s<names.length;s++)if(s!==old.sp[j]){let sp=old.sp.slice();sp[j]=s;const z=fit(sp,"independent_edge_"+j);candidates.push(...z);alts.push(...z)}inc=best(alts)}
    const sealed=JSON.stringify({b2,common,trig_discrete:trig,independent:inc});
    const selected=JSON.parse(sealed),E=prep(te),ybar=te.reduce((s,i)=>s+rows[i][d],0)/te.length,sst=te.reduce((s,i)=>s+(rows[i][d]-ybar)**2,0),results={};
    for(const [k,r] of Object.entries(selected)){let se=0,ae=0;E.forEach((x,i)=>{let e=mean+sd*predict(x,r.sp,r.coef)-rows[te[i]][d];se+=e*e;ae+=Math.abs(e)});results[k]={rmse:Math.sqrt(se/E.length),mae:ae/E.length,r2:1-se/sst,spaces:r.spaces,ridge:r.ridge,validation_rmse:r.validation_rmse}}
    return {intervals:N,stored:P,function_space_dimension:P-(d-1),candidate_ridge_fits:candidates.length,seconds:(Date.now()-t0)/1000,selected,results,candidates};
  }
  return {dataset,seed:620001,rows:rows.length,groups:groups.size,counts:{train:tr.length,validation:va.length,test:te.length,reserved:reserved.length},group_counts:{train:a,validation:b-a,test:m-b,reserved:keys.length-m},indices:{train:tr,validation:va,test:te,reserved},normalization:{lo,hi,mean,sd},outside:{validation:va.filter(i=>scale(i).some(x=>Math.abs(x)>1+1e-12)).length,test:te.filter(i=>scale(i).some(x=>Math.abs(x)>1+1e-12)).length},runs:[run(5),run(10)]};
}
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const [dataset,input,output]=process.argv.slice(2);
if(!['ccpp','concrete'].includes(dataset)||!input||!output)throw Error('usage: node mirror_pilot.mjs ccpp|concrete input.csv output.json');
const csv=readFileSync(input,'utf8');const r=pilot(csv,dataset);r.source_sha256=createHash('sha256').update(csv).digest('hex');writeFileSync(output,JSON.stringify(r,null,2)+'\n',{flag:'wx'});

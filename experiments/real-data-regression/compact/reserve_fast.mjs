// Compact, regularized additive KAN experiment on reserved groups.
// Pure numerical implementation: uniform-grid local kernels + regularized Cholesky;
// independent augmented Householder QR for selected predictions.
const DICT=['B','T1','T2','H1','H2','EP-','EP+'];
const WEIGHTS=[0,1e-6,1e-4,1e-3,1e-2,.1,1,10,100],RIDGE=1e-9;
function assert(ok,m){if(!ok)throw Error(m)}
function random(seed){let r=seed>>>0;return ()=>{r=(Math.imul(1664525,r)+1013904223)>>>0;return r/4294967296}}
function shuffle(x,seed){let a=x.slice(),r=random(seed);for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function partition(groups,k,seed){let o=shuffle(groups,seed).sort((a,b)=>b.length-a.length),bins=Array.from({length:k},()=>[]),counts=Array(k).fill(0);for(let g of o){let j=counts.indexOf(Math.min(...counts));bins[j].push(g);counts[j]+=g.length}return bins}
function prepare(csv,ref,dataset){
  let d=dataset==='ccpp'?4:8,rows=csv.trim().split(/\r?\n/).map(l=>l.split(',').map(x=>Number(x.trim()))).filter(r=>r.length===d+1&&r.every(Number.isFinite));
  assert(rows.length===(d===4?9568:1030),'row count');let reserve=new Set(ref.indices.reserved);assert(reserve.size===(d===4?7178:704),'reserve count');
  let gs=new Map(),keydim=d===4?4:7;rows.forEach((r,i)=>{let k=r.slice(0,keydim).join(',');if(!gs.has(k))gs.set(k,{x:r.slice(0,keydim),ids:[]});gs.get(k).ids.push(i)});
  let u=[...gs.values()],p=u.map((_,i)=>i);function find(i){while(i!==p[i])i=p[i];return i}
  if(d===8)for(let i=0;i<u.length;i++)for(let j=0;j<i;j++)if(u[i].x.every((x,k)=>Math.abs(x-u[j].x[k])<=1+1e-9))p[find(i)]=find(j);
  let cs=new Map();for(let i=0;i<u.length;i++){let j=find(i);if(!cs.has(j))cs.set(j,[]);cs.get(j).push(...u[i].ids)}
  let groups=[];for(let v of cs.values()){let r=v.filter(i=>reserve.has(i));assert(r.length===0||r.length===v.length,'group contamination');if(r.length)groups.push(r.sort((a,b)=>a-b))}
  groups.sort((a,b)=>a[0]-b[0]);let outer=partition(groups,5,730001);
  const plans=outer.map((_,f)=>{let te=outer[f].flat(),g=outer.filter((_,j)=>j!==f).flat(),train=g.flat(),inn=partition(g,3,730101+f);return {fold:f,train,test:te,inner:inn.map((_,j)=>({train:inn.filter((_,k)=>k!==j).flat(2),val:inn[j].flat()}))}});
  assert(plans.every(p=>p.train.length+p.test.length===reserve.size&&p.inner.every(q=>q.train.length+q.val.length===p.train.length)),'partition');
  return {dataset,d,rows,plans,groups:groups.length,reserve:reserve.size}
}
function kernels(s){
  if(s==='B')return [u=>u*u/2,u=>u,()=>1];
  if(s==='EP-'||s==='EP+'){let a=s==='EP-'?-.5:.5,b=s==='EP-'?-2:2;return [u=>(Math.expm1(b*u)/b-Math.expm1(a*u)/a)/(b-a),u=>(Math.exp(b*u)-Math.exp(a*u))/(b-a),u=>(b*Math.exp(b*u)-a*Math.exp(a*u))/(b-a)]}
  let a=Number(s.slice(1));assert(a>0,'shape');
  if(s[0]==='T')return [u=>2*Math.sin(a*u/2)**2/a**2,u=>Math.sin(a*u)/a,u=>Math.cos(a*u)];
  if(s[0]==='H')return [u=>2*Math.sinh(a*u/2)**2/a**2,u=>Math.sinh(a*u)/a,u=>Math.cosh(a*u)];
  throw Error(s)
}
function basis(n,s){
  let h=2/n,w=n+2,[K,K1,K2]=kernels(s);let P=K(h),Q=K(-h),dP=K1(h),dQ=-K1(-h),den=P*dQ+Q*dP,cl=dQ/den,cr=dP/den;
  function vals(u,der=0){let k=der===0?K:K2,l=k(u-h)*cr,r=k(u)*cl;return [l,(der===0?1:0)-l-r,r]}
  function sparse(x){x=Math.max(-1,Math.min(1,x));let k=Math.max(0,Math.min(n-1,Math.floor((x+1)/h))),u=Math.max(0,Math.min(h,x+1-k*h));let v=vals(u);return [k,...v]}
  let J=[];for(let k=1;k<n;k++){let row=Array(w).fill(0),a=vals(h,2),b=vals(0,2);for(let j=0;j<3;j++){row[k-1+j]-=h*h*a[j];row[k+j]+=h*h*b[j]}J.push(row)}
  for(let i=0;i<=100;i++){let z=sparse(-1+2*i/100);assert(Math.min(...z.slice(1))>=-1e-12&&Math.abs(z.slice(1).reduce((a,b)=>a+b,0)-1)<1e-12,'basis positivity')}
  let jt=new Float64Array(w*w);for(let r of J)for(let i=0;i<w;i++)for(let j=0;j<=i;j++)jt[i*w+j]+=r[i]*r[j];
  return {sparse,J,jt}
}
function normalize(rows,ids,d,transform){
  const x=(r,j)=>transform==='log_age'&&j===d-1?Math.log(r[j]):r[j];
  let lo=Array(d).fill(Infinity),hi=Array(d).fill(-Infinity),mu=0;for(let i of ids){let r=rows[i];mu+=r[d];for(let j=0;j<d;j++){let v=x(r,j);lo[j]=Math.min(lo[j],v);hi[j]=Math.max(hi[j],v)}}mu/=ids.length;
  let sd=Math.sqrt(ids.reduce((s,i)=>s+(rows[i][d]-mu)**2,0)/ids.length);assert(sd>0,'target scale');
  function apply(i){let r=rows[i],z=lo.map((l,j)=>hi[j]===l?0:2*(x(r,j)-l)/(hi[j]-l)-1);return {x:z.map(v=>Math.max(-1,Math.min(1,v))),outside:z.some(v=>Math.abs(v)>1+1e-12),y:(r[d]-mu)/sd}}
  return {lo,hi,mu,sd,apply}
}
function chol(G,z,p,n,w,sp,bases,penalty,kind){
  let A=G.slice(),L=new Float64Array(p*p),d=sp.length;
  for(let i=0;i<p;i++)A[i*p+i]+=n*RIDGE;
  if(kind==='ridge'){for(let i=0;i<p;i++)A[i*p+i]+=n*penalty}
  else if(penalty!==0)for(let j=0;j<d;j++){let R=bases(sp[j]).jt,o=j*w;for(let a=0;a<w;a++)for(let b=0;b<=a;b++)A[(o+a)*p+o+b]+=n*penalty*R[a*w+b]}
  for(let i=0;i<p;i++)for(let j=0;j<=i;j++){let v=A[i*p+j];for(let k=0;k<j;k++)v-=L[i*p+k]*L[j*p+k];if(i===j){assert(v>0,'non SPD');L[i*p+j]=Math.sqrt(v)}else L[i*p+j]=v/L[j*p+j]}
  let c=new Float64Array(p);for(let i=0;i<p;i++){let v=z[i];for(let j=0;j<i;j++)v-=L[i*p+j]*c[j];c[i]=v/L[i*p+i]}for(let i=p-1;i>=0;i--){let v=c[i];for(let j=i+1;j<p;j++)v-=L[j*p+i]*c[j];c[i]=v/L[i*p+i]}
  let maxres=0;for(let i=0;i<p;i++){let r=-z[i];for(let j=0;j<p;j++)r+=A[Math.max(i,j)*p+Math.min(i,j)]*c[j];maxres=Math.max(maxres,Math.abs(r))}assert(maxres<1e-6*Math.max(1,n),'normal equation residual');
  return c
}
function system(pre,sp,w,d,bases){
  let p=w*d,G=new Float64Array(p*p),z=new Float64Array(p),ix=new Int32Array(3*d),v=new Float64Array(3*d);
  for(let i=0;i<pre.length;i++){let r=pre[i];for(let j=0;j<d;j++){let b=r.x[j][sp[j]];for(let t=0;t<3;t++){ix[3*j+t]=j*w+b[0]+t;v[3*j+t]=b[t+1]}}for(let j=0;j<ix.length;j++){z[ix[j]]+=v[j]*r.y;for(let k=0;k<=j;k++)G[ix[j]*p+ix[k]]+=v[j]*v[k]}}
  return {G,z}
}
function pred(r,sp,c,w){let y=0;for(let j=0;j<sp.length;j++){let b=r.x[j][sp[j]],o=j*w+b[0];y+=b[1]*c[o]+b[2]*c[o+1]+b[3]*c[o+2]}return y}
function prepFactory(rows,d,n,ids,transform,bases,norm){
  let pre=ids.map(i=>{let r=norm.apply(i);return {values:r.x,x:Array.from({length:d},()=>Object.create(null)),y:r.y,outside:r.outside}});
  let done=new Set();return {pre,ensure(sp){for(let j=0;j<d;j++){let key=j+':'+sp[j];if(done.has(key))continue;done.add(key);let b=bases(sp[j]);for(let r of pre)r.x[j][sp[j]]=b.sparse(r.values[j])}}}
}

// Execution-only acceleration: cache sufficient statistics across coordinate trials.
// For jump paths use Woodbury with base Cholesky; fall back to direct solve
// if the independently checked normal equations are not satisfied.
function cachedSystem(pre,sp,w,d,bases){
  if(!pre._stats)pre._stats={z:new Map(),blocks:new Map(),yy:pre.reduce((s,r)=>s+r.y*r.y,0)};
  const C=pre._stats,p=w*d,G=new Float64Array(p*p),z=new Float64Array(p);
  for(let j=0;j<d;j++){
    let key=j+':'+sp[j];if(!C.z.has(key)){let v=new Float64Array(w);for(let r of pre){let a=r.x[j][sp[j]];for(let k=0;k<3;k++)v[a[0]+k]+=a[k+1]*r.y}C.z.set(key,v)}
    z.set(C.z.get(key),j*w);
    for(let k=0;k<=j;k++){let kk=key+'|'+k+':'+sp[k];if(!C.blocks.has(kk)){let B=new Float64Array(w*w);for(let r of pre){let a=r.x[j][sp[j]],b=r.x[k][sp[k]];for(let u=0;u<3;u++){let off=(a[0]+u)*w+b[0],v=a[u+1];B[off]+=v*b[1];B[off+1]+=v*b[2];B[off+2]+=v*b[3]}}C.blocks.set(kk,B)}
      let B=C.blocks.get(kk);for(let u=0;u<w;u++)for(let v=0;v<(j===k?u+1:w);v++)G[(j*w+u)*p+k*w+v]=B[u*w+v];
    }
  }return {G,z,yy:C.yy}
}
function factor(A,p){let L=new Float64Array(p*p);for(let i=0;i<p;i++){let ii=i*p;for(let j=0;j<=i;j++){let jj=j*p,v=A[ii+j];for(let k=0;k<j;k++)v-=L[ii+k]*L[jj+k];assert(j!==i||v>0,'factor SPD');L[ii+j]=i===j?Math.sqrt(v):v/L[jj+j]}}return L}
function solveFactor(L,z,p){let c=Float64Array.from(z);for(let i=0;i<p;i++){let v=c[i],ii=i*p;for(let j=0;j<i;j++)v-=L[ii+j]*c[j];c[i]=v/L[ii+i]}for(let i=p-1;i>=0;i--){let v=c[i];for(let j=i+1;j<p;j++)v-=L[j*p+i]*c[j];c[i]=v/L[i*p+i]}return c}
function sse(G,z,yy,c,p){let q=yy;for(let i=0;i<p;i++){let v=c[i],off=i*p;q+=v*(G[off+i]*v-2*z[i]);for(let j=0;j<i;j++)q+=2*v*G[off+j]*c[j]}return Math.max(0,q)}
function normalResidual(G,z,c,p,n,sp,bases,w,penalty,kind){
  let e=Float64Array.from(z,x=>-x);for(let i=0;i<p;i++){let off=i*p;e[i]+=(G[off+i]+n*RIDGE)*c[i];for(let j=0;j<i;j++){let v=G[off+j];e[i]+=v*c[j];e[j]+=v*c[i]}}
  if(kind==='ridge'){for(let i=0;i<p;i++)e[i]+=n*penalty*c[i]}
  else if(penalty!==0){for(let j=0;j<sp.length;j++)for(let row of bases(sp[j]).J){let o=j*w,v=0;for(let k=0;k<w;k++)v+=row[k]*c[o+k];v*=n*penalty;for(let k=0;k<w;k++)e[o+k]+=v*row[k]}}
  let q=0;for(let v of e)q=Math.max(q,Math.abs(v));return q;
}
function allFits(G,z,p,n,w,sp,bases,kind,stats){
  if(kind==='ridge')return WEIGHTS.map(a=>chol(G,z,p,n,w,sp,bases,a,kind));
  let A=G.slice();for(let i=0;i<p;i++)A[i*p+i]+=n*RIDGE;
  let L=factor(A,p),c0=solveFactor(L,z,p),D=[],K=[];
  for(let j=0;j<sp.length;j++)for(let row of bases(sp[j]).J){let a=new Float64Array(p);a.set(row,j*w);D.push(a);K.push(solveFactor(L,a,p))}
  let r=D.length,S=new Float64Array(r*r),v=new Float64Array(r);
  for(let i=0;i<r;i++){for(let k=0;k<p;k++)v[i]+=D[i][k]*c0[k];for(let j=0;j<=i;j++){let a=0;for(let k=0;k<p;k++)a+=D[i][k]*K[j][k];S[i*r+j]=a}}
  return WEIGHTS.map(a=>{let c;if(a===0)c=c0.slice();else {let B=S.slice();for(let i=0;i<r;i++)B[i*r+i]+=1/(n*a);try{let q=solveFactor(factor(B,r),v,r);c=c0.slice();for(let j=0;j<r;j++)for(let k=0;k<p;k++)c[k]-=K[j][k]*q[j]}catch(err){c=null}}
    let residual=c?normalResidual(G,z,c,p,n,sp,bases,w,a,kind):Infinity;
    if(!(residual<1e-8*Math.max(1,n))){stats.fallback++;c=chol(G,z,p,n,w,sp,bases,a,kind)}
    return c
  })
}

function makeFit(rows,d,n,kind,transform,plan){
  let w=n+2,p=d*w,bb=new Map();function bases(s){if(!bb.has(s))bb.set(s,basis(n,s));return bb.get(s)}
  let inner=plan.inner.map(q=>{let norm=normalize(rows,q.train,d,transform);return {norm,t:prepFactory(rows,d,n,q.train,transform,bases,norm),v:prepFactory(rows,d,n,q.val,transform,bases,norm)}}),cache=new Map(),trace=[],ntotal=inner.reduce((s,q)=>s+q.v.pre.length,0);
  function fit(sp){
    let key=sp.join('|');if(cache.has(key))return cache.get(key);let start=Date.now(),errs=WEIGHTS.map(()=>0);
    let stats={fallback:0};for(let q of inner){q.t.ensure(sp);q.v.ensure(sp);let {G,z}=cachedSystem(q.t.pre,sp,w,d,bases),V=cachedSystem(q.v.pre,sp,w,d,bases),cs=allFits(G,z,p,q.t.pre.length,w,sp,bases,kind,stats);for(let j=0;j<WEIGHTS.length;j++)errs[j]+=sse(V.G,V.z,V.yy,cs[j],p)*q.norm.sd**2}
    let cv=errs.map(x=>Math.sqrt(x/ntotal)),idx=cv.indexOf(Math.min(...cv)),r={spaces:sp.slice(),weight:WEIGHTS[idx],cv:cv[idx],path:cv,woodbury_fallbacks:stats.fallback,seconds:(Date.now()-start)/1000};cache.set(key,r);trace.push(r);return r
  }
  function search(dict,refine=false){let used=new Set(),f=sp=>{used.add(sp.join('|'));return fit(sp)},cost=()=>({solves:used.size*WEIGHTS.length*3,seconds:[...used].reduce((s,k)=>s+cache.get(k).seconds,0)});
    let best=xs=>xs.reduce((a,b)=>a.cv<=b.cv?a:b),com=best(dict.map(s=>f(Array(d).fill(s)))),cc=cost(),inc=com;
    for(let j=0;j<d;j++){let prev=inc,alts=[prev];for(let s of dict)if(s!==prev.spaces[j]){let sp=prev.spaces.slice();sp[j]=s;alts.push(f(sp))}inc=best(alts)}
    let discrete={...inc,...cost()};
    if(refine){let step=(n-.1)/6,ratio=(Math.sqrt(5)-1)/2;for(let j=0;j<d;j++){let prev=inc,center=Number(prev.spaces[j].slice(1)),a=Math.max(.1,center-step),b=Math.min(n,center+step),alts=[prev],point=g=>{let sp=prev.spaces.slice();sp[j]='T'+g.toFixed(8);let r=f(sp);alts.push(r);return r};let x1=b-ratio*(b-a),x2=a+ratio*(b-a),r1=point(x1),r2=point(x2);for(let k=0;k<6;k++){if(r1.cv<=r2.cv){b=x2;x2=x1;r2=r1;x1=b-ratio*(b-a);r1=point(x1)}else{a=x1;x1=x2;r1=r2;x2=a+ratio*(b-a);r2=point(x2)}}inc=best(alts)}}
    return {common:{...com,...cc},discrete,independent:{...inc,...cost()}}
  }
  let b2=fit(Array(d).fill('B')),b2out={...b2,solves:WEIGHTS.length*3},mixed=search(DICT),trig=search(Array.from({length:7},(_,j)=>'T'+(.1+(n-.1)*j/6).toFixed(8)),true);
  let arms={b2:b2out,common:mixed.common,independent:mixed.independent,trig_common:trig.common,trig_grid:trig.discrete,trig_refined:trig.independent};
  let norm=normalize(rows,plan.train,d,transform),outer=prepFactory(rows,d,n,plan.train,transform,bases,norm);
  for(let r of Object.values(arms)){let st=Date.now();outer.ensure(r.spaces);let {G,z}=system(outer.pre,r.spaces,w,d,bases);let c=chol(G,z,p,outer.pre.length,w,r.spaces,bases,r.weight,kind);r.coef=Array.from(c);r.refit_seconds=(Date.now()-st)/1000;r.train_rmse=Math.sqrt(outer.pre.reduce((s,x)=>s+(pred(x,r.spaces,c,w)-x.y)**2,0)/outer.pre.length)*norm.sd;r.normalization={lo:norm.lo,hi:norm.hi,mu:norm.mu,sd:norm.sd};r.shape_parameters=r===arms.trig_refined?d:0}
  return {n,kind,transform,stored:p,gauge_dimension:p-d+1,arms,trace,unique_solves:trace.length*WEIGHTS.length*3+Object.keys(arms).length}
}
function fitFold(data,f){
  let plan=data.plans[f],runs=[],t=Date.now();for(let n of [2,3])for(let [kind,transform] of (data.dataset==='concrete'?[['jump','raw'],['ridge','raw'],['jump','log_age']]:[['jump','raw'],['ridge','raw']]))runs.push(makeFit(data.rows,data.d,n,kind,transform,plan));
  return {dataset:data.dataset,fold:f,reserve:data.reserve,groups:data.groups,plan,runs,seconds:(Date.now()-t)/1000}
}
// Independent augmented Householder QR. A contains the real dense design plus ridge and penalty rows.
function qr(A,y,N,p){let b=Float64Array.from(y);for(let k=0;k<p;k++){let ss=0;for(let i=k;i<N;i++)ss+=A[i*p+k]**2;let norm=Math.sqrt(ss),alpha=A[k*p+k]>=0?-norm:norm;let v=new Float64Array(N-k);v[0]=A[k*p+k]-alpha;let vv=v[0]**2;for(let i=k+1;i<N;i++){v[i-k]=A[i*p+k];vv+=v[i-k]**2}assert(vv>0,'rank deficient QR');for(let j=k;j<p;j++){let q=0;for(let i=k;i<N;i++)q+=v[i-k]*A[i*p+j];q*=2/vv;for(let i=k;i<N;i++)A[i*p+j]-=q*v[i-k]}let q=0;for(let i=k;i<N;i++)q+=v[i-k]*b[i];q*=2/vv;for(let i=k;i<N;i++)b[i]-=q*v[i-k]}let c=new Float64Array(p);for(let i=p-1;i>=0;i--){let q=b[i];for(let j=i+1;j<p;j++)q-=A[i*p+j]*c[j];c[i]=q/A[i*p+i]}return c}
function evaluateFold(data,record){
  let {rows,d}=data,plan=data.plans[record.fold];assert(JSON.stringify(plan)===JSON.stringify(record.plan),'plan mismatch');let results=[];
  for(let run of record.runs){let {n,kind,transform,stored:p}=run,w=n+2;let norm=normalize(rows,plan.train,d,transform),bb=new Map();function bases(s){if(!bb.has(s))bb.set(s,basis(n,s));return bb.get(s)}let E=prepFactory(rows,d,n,plan.test,transform,bases,norm),T=prepFactory(rows,d,n,plan.train,transform,bases,norm);
    for(let [arm,r] of Object.entries(run.arms)){let sp=r.spaces;assert(JSON.stringify(r.normalization)===JSON.stringify({lo:norm.lo,hi:norm.hi,mu:norm.mu,sd:norm.sd}),'normalization mismatch');E.ensure(sp);T.ensure(sp);let nt=T.pre.length,pen=kind==='jump'?d*(n-1):p,N=nt+p+pen,A=new Float64Array(N*p),Y=new Float64Array(N);
      for(let i=0;i<nt;i++){let t=T.pre[i];Y[i]=t.y;for(let j=0;j<d;j++){let z=t.x[j][sp[j]];for(let l=0;l<3;l++)A[i*p+j*w+z[0]+l]=z[l+1]}}
      for(let j=0;j<p;j++)A[(nt+j)*p+j]=Math.sqrt(nt*RIDGE);
      if(kind==='ridge'){for(let j=0;j<p;j++)A[(nt+p+j)*p+j]=Math.sqrt(nt*r.weight)}
      else{let scale=Math.sqrt(nt*r.weight);for(let j=0;j<d;j++){let J=bases(sp[j]).J;for(let k=0;k<n-1;k++)for(let l=0;l<w;l++)A[(nt+p+j*(n-1)+k)*p+j*w+l]=scale*J[k][l]}}
      let c=qr(A,Y,N,p),se=0,ae=0,ss=0,so=0,si=0,no=0,delta=0,yy=E.pre.reduce((s,x)=>s+x.y,0)/E.pre.length;for(let x of E.pre){let y=pred(x,sp,r.coef,w),err=(y-x.y)*norm.sd;delta=Math.max(delta,Math.abs(y-pred(x,sp,c,w)));se+=err**2;ae+=Math.abs(err);ss+=((x.y-yy)*norm.sd)**2;if(x.outside){no++;so+=err**2}else si+=err**2}
      assert(delta<2e-6,'QR prediction mismatch '+delta);results.push({dataset:data.dataset,fold:record.fold,n,kind,transform,arm,stored:p,gauge_dimension:run.gauge_dimension,rmse:Math.sqrt(se/E.pre.length),mae:ae/E.pre.length,r2:1-se/ss,cv:r.cv,train:r.train_rmse,weight:r.weight,spaces:sp,solves:r.solves,seconds:r.seconds,refit_seconds:r.refit_seconds,shape_parameters:r.shape_parameters,qr_delta:delta,outside:no,outside_rmse:no?Math.sqrt(so/no):null,inside_rmse:E.pre.length>no?Math.sqrt(si/(E.pre.length-no)):null,test_count:E.pre.length})
    }
  }return results
}
// NODE_CLI
import {readFileSync,writeFileSync} from 'node:fs';
const [stage,dataset,csv,ref,fold,input,output]=process.argv.slice(2);
const data=prepare(readFileSync(csv,'utf8'),JSON.parse(readFileSync(ref,'utf8')),dataset);
if(stage==='fit'){writeFileSync(output,JSON.stringify(fitFold(data,Number(fold)))+'\n',{flag:'wx'})}
else if(stage==='evaluate'){writeFileSync(output,JSON.stringify(evaluateFold(data,JSON.parse(readFileSync(input,'utf8'))))+'\n',{flag:'wx'})}
else throw Error('stage fit or evaluate');

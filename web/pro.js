"use strict";
// The full graph index is scanned once. The trees see only the shortlisted rows.
function makeEngine(data) {
 const unpack=(s,t)=>new t(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
 const G=unpack(data.graph,Int8Array), cf=unpack(data.cf,Int8Array);
 const attr=unpack(data.static,Float32Array), genres=unpack(data.tags,Uint8Array);
 const count=data.films.length, ng=genres.length/count;
 const dot=(a,i,j,n)=>{let v=0;for(let k=0;k<n;k++)v+=a[i*n+k]*a[j*n+k];return v;};
 const norm=Array.from({length:count},(_,i)=>Math.max(1,Math.sqrt(dot(G,i,i,64))));
 const sum=a=>a.reduce((x,y)=>x+y,0), mean=a=>sum(a)/a.length, f=Math.fround;
 function predict(j, seeds, rank) {
  const a=attr.subarray(j*8,j*8+8);
  const g=seeds.map(i=>dot(G,i,j,64));
  const c=seeds.map(i=>dot(cf,i,j,32));
  const cos=g.map((v,k)=>v/(norm[seeds[k]]*norm[j]));
  const sim=seeds.map(i=>{
   const match=dot(genres,i,j,ng);
   return f(match/(a[6]+attr[i*8+6]-match));
  });
  const dy=seeds.map(i=>a[5]-attr[i*8+5]);
  const pop=f(mean(seeds.map(i=>attr[i*8])));
  const values=[mean(g),Math.max(...g),Math.min(...g),mean(cos),Math.max(...cos),
   mean(c),Math.max(...c),Math.min(...c),...a.subarray(0,7),mean(sim),Math.max(...sim),
   mean(dy.map(Math.abs)),Math.min(...dy.map(Math.abs)),mean(dy),pop,a[0]-pop,rank,a[7]].map(f);
  let score=0;
  for(let tree of data.trees){
   while(typeof tree!=='number')tree=values[tree[0]]<=tree[1]?tree[2]:tree[3];
   score+=tree;
  }
  return score;
 }
 function run(seeds, hidden, mode=0) {
  const skip=new Set([...seeds,...hidden]), {width,strength}=data.config;
  const query=new Int32Array(64);
  for(const i of seeds)for(let k=0;k<64;k++)query[k]+=G[64*i+k];
  // Min-heap keeps only K candidates. Lower item ID wins exact ties.
  const heap=[];
  const worse=(a,b)=>a.s<b.s||(a.s===b.s&&a.i>b.i);
  for(let i=0;i<count;i++){
   if(skip.has(i))continue;
   let s=0;
   if(!seeds.length)s=attr[i*8];
   else for(let k=0;k<64;k++)s+=G[i*64+k]*query[k];
   if(heap.length===width && s<=heap[0].s)continue;
   const v={i,s};
   if(heap.length<width){
    let j=heap.length;
    while(j>0&&worse(v,heap[(j-1)>>1])){heap[j]=heap[(j-1)>>1];j=(j-1)>>1;}
    heap[j]=v;
   }else{
    let j=0;
    while(2*j+1<width){
     let child=2*j+1;
     if(child+1<width&&worse(heap[child+1],heap[child]))child++;
     if(!worse(heap[child],v))break;
     heap[j]=heap[child];j=child;
    }
    heap[j]=v;
   }
  }
  heap.sort((a,b)=>b.s-a.s||a.i-b.i);
  if(!seeds.length)return heap.map((r,k)=>({...r,initial:k+1,final:k+1}));
  heap.forEach((r,k)=>{r.initial=k+1;r.raw=predict(r.i,seeds,k);});
  heap.sort((a,b)=>b.raw-a.raw||a.initial-b.initial);
  const w=mode===1?0:mode===2?1:strength;
  heap.forEach((r,k)=>{r.tree=k+1;r.score=w/(10+k)+(1-w)/(9+r.initial);});
  heap.sort((a,b)=>b.score-a.score||a.initial-b.initial);
  heap.forEach((r,k)=>r.final=k+1);
  return heap;
 }
 return run;
}
const compact=makeEngine(db);
function proStart(){
 $('match').textContent='融合';
 $('diverse').textContent='召回';
 $('explore').textContent='精排';
 document.querySelector('nav strong').insertAdjacentHTML('beforeend','<sup>PRO</sup>');
 const hero=document.querySelector('.hero div');
 hero.querySelector('span').textContent='01  /  LIGHTGCN  ×  LAMBDARANK';
 hero.querySelector('h1').textContent='一部电影如何入选？';
 hero.querySelector('p').textContent='切换召回、精排与融合，看看你的偏好如何改变名次。';
 document.querySelector('article .note').insertAdjacentHTML('afterend','<div class="flow" id="flow"></div>');
}
function proList(){
 const list=compact(profile,hidden,mode);
 const active=profile.length>0;
 const text=mode===1?'按图向量相似度排列':mode===2?'按排序树预测分排列':'按两路排名加权融合';
 $('context').textContent=active?text:'未选择偏好，按训练期高分人数排序';
 $('diverse').disabled=!active;
 $('match').classList.toggle('on',!active||!mode);
 if(!active)$('diverse').classList.remove('on');
 const chip=(num,title)=>'<div><b>'+num+'</b>'+title+'</div>';
 $('flow').innerHTML=chip((N-hidden.size-profile.length).toLocaleString('en-US'),'候选')+'›'+
   chip(active?list.length:'—','召回')+'›'+chip(active?db.trees.length:'—','棵树')+'›'+chip(Math.min(list.length,10),'推荐');
 return list.slice(0,10).map(r=>({...movies[r.i],...r}));
}
function movement(m){
 if(!profile.length)return '';
 const d=m.initial-m.final;
 return '<span class="movement '+(d<0?'down':'')+'">'+(d>0?'↑ '+d:d<0?'↓ '+(-d):'—')+'</span>';
}
function proWhy(i){
 const m=compact(profile,hidden,mode).find(x=>x.i===i);
 if(!profile.length)return '训练期共有 '+movies[i].n+' 人为这部电影打出高分。';
 let html='<strong>召回第 '+m.initial+' 名　精排第 '+m.tree+' 名　当前第 '+m.final+' 名</strong>';
 if(mode===0)html+='<p>精排名次权重 '+Math.round(db.config.strength*100)+'%，召回名次权重 '+Math.round(100*(1-db.config.strength))+'%。按加权倒数排名合并。</p>';
 html+='<h4>如果少选一部，会怎样？</h4><p>保持已看列表不变，逐一去掉偏好并重新计算。只剩一部时，移除后回到热门榜。</p>';
 for(const j of profile){
  const other=compact(profile.filter(v=>v!==j),new Set([...hidden,...profile]),mode);
  const row=other.find(v=>v.i===i);
  const delta=row?row.final-m.final:null;
  const result=!row?'跌出前 '+db.config.width:delta===0?'名次不变':'第 '+row.final+' 名 '+(delta>0?'↓ '+delta:'↑ '+(-delta));
  html+='<div class="effect"><span>去掉《'+safe(movies[j].name)+'》</span><b>'+result+'</b></div>';
 }
 return html;
}
function proReport(){
 const p=db.stats, m=p.metrics, sz=p.sizes;
 const pc=x=>(100*x).toFixed(2)+'%', n=x=>x.toFixed(4);
 const row=(name,v,css='')=>'<tr class="'+css+'"><td>'+name+'</td><td>'+n(v.ndcg)+'</td><td>'+pc(v.recall)+'</td><td>'+pc(v.hit)+'</td><td>'+pc(v.coverage)+'</td></tr>';
 const windows=[...db.rolling,p].map((s,i)=>'<tr><td>'+(['早期 A','早期 B','主实验'][i])+'</td><td>'+s.test.evaluated+'</td><td>'+pc(s.metrics.previous.recall)+'</td><td>'+pc(s.metrics.deployed.recall)+'</td><td>'+n(s.paired.previous.mean)+'</td></tr>').join('');
 $('bench').innerHTML='<div><span class="eyebrow">02 / TWO-STAGE RANKING</span><h1>小模型，能否找回更多喜欢的电影？</h1><p>先从 3,400 部电影中排除已评分影片，再用图向量选出 '+p.config.width+' 部候选。排序树结合协同过滤、类型、年代和热度等 24 个特征，重新计算名次。</p>'+
 '<div class="flow"><div><b>'+pc(1-sz.compact_bytes/sz.previous_bytes)+'</b>核心体积减少</div><div><b>'+pc(m.deployed.recall)+'</b>召回率</div><div><b>'+pc(m.deployed.hit)+'</b>命中率</div></div></div>'+
 '<div><h2>同一批 '+p.test.evaluated+' 位新用户 · 前十名</h2><table><tr><th>方案</th><th>NDCG</th><th>召回率</th><th>命中率</th><th>片库覆盖率</th></tr>'+
 row('旧版矩阵',m.previous)+row('仅图向量召回',m.retrieval)+row('仅按树得分精排',m.lambdarank)+row('融合部署版',m.deployed,'best')+'</table><p>命中率看是否至少找到一部，召回率按用户计算找回的目标占比。主实验召回率变化的配对 95% 区间为 '+p.paired.recall.ci.map(x=>(x*100).toFixed(2)).join(' 至 ')+' 个百分点。NDCG 的差异区间包含零。</p></div>'+
 '<div><h2>更早的时间段也成立吗？</h2><table><tr><th>窗口</th><th>用户数</th><th>旧版召回率</th><th>新版召回率</th><th>NDCG 变化</th></tr>'+windows+'</table><p>各窗口分别训练，测试用户互不重叠。三个时间段的召回率均上升，排序质量变化方向不一致。历史回测仍属于同一数据源。</p></div>'+
 '<div><h2>体积如何计算？</h2><p>旧版保存每对电影的关系。新版保存每部电影的两组向量、类型、统计特征与排序树，参数从 '+(sz.previous_bytes/1e6).toFixed(2)+' MB 缩至 '+(sz.compact_bytes/1e6).toFixed(2)+' MB。两边均不计片名、界面与网页编码开销。召回仍需扫描所有向量。</p></div>';
}

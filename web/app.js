"use strict";
const $=id=>document.getElementById(id);
const safe=s=>String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const cn={1:"玩具总动员",32:"十二猴子",34:"小猪宝贝",50:"非常嫌疑犯",110:"勇敢的心",111:"出租车司机",150:"阿波罗13号",260:"星球大战：新希望",296:"低俗小说",318:"肖申克的救赎",356:"阿甘正传",457:"亡命天涯",480:"侏罗纪公园",527:"辛德勒的名单",541:"银翼杀手",589:"终结者2：审判日",590:"与狼共舞",593:"沉默的羔羊",608:"冰血暴",750:"奇爱博士",780:"独立日",858:"教父",904:"后窗",908:"西北偏北",912:"卡萨布兰卡",919:"绿野仙踪",923:"公民凯恩",924:"2001太空漫游",1036:"虎胆龙威",1089:"落水狗",1097:"E.T. 外星人",1193:"飞越疯人院",1196:"星球大战：帝国反击战",1197:"公主新娘",1198:"夺宝奇兵",1200:"异形2",1208:"现代启示录",1210:"星球大战：绝地归来",1213:"好家伙",1214:"异形",1219:"惊魂记",1221:"教父2",1222:"全金属外壳",1225:"莫扎特传",1230:"安妮·霍尔",1240:"终结者",1247:"毕业生",1252:"唐人街",1259:"伴我同行",1265:"土拨鼠之日",1270:"回到未来",1291:"夺宝奇兵3",1307:"当哈利遇到莎莉",1358:"弹簧刀",1387:"大白鲨",1580:"黑衣人",1617:"洛城机密",1704:"心灵捕手",1961:"雨人",2028:"拯救大兵瑞恩",2355:"虫虫危机",2396:"莎翁情史",2571:"黑客帝国",2628:"星球大战前传：幽灵的威胁",2716:"捉鬼敢死队",2762:"第六感",2858:"美国丽人",2916:"全面回忆",2959:"搏击俱乐部",2997:"成为约翰·马尔科维奇",3114:"玩具总动员2",3147:"绿里奇迹",3578:"角斗士"};
const genre={Action:"动作",Adventure:"冒险",Animation:"动画","Children's":"家庭",Comedy:"喜剧",Crime:"犯罪",Documentary:"纪录片",Drama:"剧情",Fantasy:"奇幻","Film-Noir":"黑色电影",Horror:"恐怖",Musical:"歌舞",Mystery:"悬疑",Romance:"爱情","Sci-Fi":"科幻",Thriller:"惊悚",War:"战争",Western:"西部"};
const decode=(s,type)=>new type(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
const W=db.trees?null:decode(db.codes,Int8Array), scale=db.trees?null:decode(db.scale,Float32Array), bias=db.trees?null:decode(db.bias,Float32Array);
const movies=db.films.map(([id,title,tags,n],i)=>({id,i,title,tags,n,name:cn[id]||title.replace(/ \(\d{4}\)$/,""),sub:cn[id]?title:"#"+id+" · "+title.slice(-6)}));
const N=movies.length, byID=id=>movies.find(m=>m.id===id).i;
const presets={"科幻冒险":[2571,260,541,1270,480],"悬疑犯罪":[50,593,1617,608,858],"温情喜剧":[1,356,1265,1307,34]};
let profile=presets["科幻冒险"].map(byID), hidden=new Set(), mode=0;
function art(id){
 const colors=[["#133846","#75b0a8","#ffb44d"],["#e97148","#632e31","#ffdf9e"],["#354061","#b7b8ea","#fc8e68"],["#eeb453","#a74a34","#fef4c8"],["#23645e","#97d2b8","#ffc894"],["#253f69","#739fcc","#fff1ca"],["#8c3751","#ec8867","#fbcf89"]];
 const [a,b,c]=colors[id%colors.length], x=12+id%28,y=17+id%25;
 const shape=[ '<path d="M0 55L16 22L40 59L60 31V80H0Z"/>','<path d="M0 62Q22 17 60 46V80H0Z"/>','<path d="M0 60H9V32H19V54H29V43H43V18H53V56H60V80H0Z"/>','<path d="M0 60L60 29V80H0Z"/>'][id%4];
 return '<svg aria-hidden="true" viewBox="0 0 60 80"><rect width="60" height="80" fill="'+a+'"/><circle cx="'+x+'" cy="'+y+'" r="'+(10+id%12)+'" fill="'+c+'"/><g fill="'+b+'">'+shape+'</g><path d="M0 70L60 52V80H0Z" fill="'+a+'"/><path d="M7 72H32M7 75H21" stroke="'+c+'"/></svg>';
}
function similarity(a,b){
 const hits=a.tags.filter(g=>b.tags.includes(g)).length;
 return hits/(a.tags.length+b.tags.length-hits);
}
const correction=db.trees?null:decode(db.penalty,Float32Array);
function recommend(seeds,blocked,mode){
 const mmr=mode===1;
 const skip=new Set([...blocked,...seeds]);
 const scores=Float32Array.from(bias);
 for(const j of seeds)for(let i=0;i<N;i++)scores[i]+=W[j*N+i]*scale[j];
 if(!seeds.length)for(const m of movies)scores[m.i]=m.n;
 if(mode===2&&seeds.length)for(let i=0;i<N;i++)scores[i]-=correction[i]*(seeds.length/5);
 const ranks=movies.filter(m=>!skip.has(m.i)).sort((a,b)=>scores[b.i]-scores[a.i]||a.i-b.i).slice(0,100);
 const chosen=[],penalties=ranks.map(()=>0);
 if(mmr){
  while(chosen.length<Math.min(10,ranks.length)){
   let best=-1,max=-Infinity;
   ranks.forEach((m,i)=>{const s=1/(1+i/10)-.25*penalties[i];if(s>max){max=s;best=i;}});
   chosen.push(ranks[best]);
   ranks.forEach((m,i)=>penalties[i]=Math.max(penalties[i],similarity(m,ranks[best])));
   penalties[best]=Infinity;
  }
 }
 return (mmr?chosen:ranks.slice(0,10)).map(m=>({...m,score:scores[m.i],pos:ranks.indexOf(m)+1}));
}
function label(m){return '<div><strong title="'+safe(m.title)+'">'+safe(m.name)+'</strong><p>'+safe(m.sub)+'</p></div>';}
function detail(m){
 if(db.trees)return '';
 if(!profile.length)return '训练窗口内共有 '+m.n+' 位用户给过这部电影 4 星或 5 星。';
 const terms=profile.map(j=>[movies[j].name,W[j*N+m.i]*scale[j]]).sort((a,b)=>b[1]-a[1]);
 const max=Math.max(...terms.map(t=>Math.abs(t[1])),1e-8);
 return '<b>匹配分 '+m.score.toFixed(3)+' · 原始排名 '+m.pos+'</b><p>每行是已选电影的加分或减分，另有偏置 '+bias[m.i].toFixed(3)+'。分数只用于排序。'+(mode===2?'热度修正 '+(-correction[m.i]*profile.length/5).toFixed(3)+' 已计入匹配分。':mode===1?'多样模式还会对类型重复的电影降权。':'')+'</p>'+terms.map(([name,v])=>'<div class="why"><span>'+safe(name)+'</span><i class="'+(v<0?'neg':'')+'" style="width:'+Math.abs(36*v/max)+'%"></i>'+(v>0?'+':'')+v.toFixed(3)+'</div>').join('');
}
function render(){
 $('presets').innerHTML=Object.entries(presets).map(([p,ids])=>'<button data-preset="'+p+'" class="'+(String(ids.map(byID))===String(profile)?'on':'')+'">'+p+'</button>').join("");
 $('count').textContent=profile.length+" / 5";
 $('shelf').innerHTML=profile.map(i=>'<div class="pick">'+art(movies[i].id)+label(movies[i])+'<button aria-label="移除 '+safe(movies[i].name)+'" data-remove="'+i+'">×</button></div>').join("");
 $('headline').textContent=profile.length?'为你推荐':'热门电影';
 $('diverse').classList.toggle('on',mode===1);
 $('explore').classList.toggle('on',mode===2);
 $('explore').disabled=!profile.length;
 $('match').classList.toggle('on',!mode);
 $('context').textContent=(mode===2?'降低热门电影的排序优势':mode===1?'从前 100 部中平衡类型差异':profile.length?'按你的偏好实时排序':'按训练集高分人数排序')+' · '+(N-hidden.size-profile.length).toLocaleString('en-US')+' 部候选';
 $('restore').textContent=hidden.size?'撤销隐藏 ('+hidden.size+')':'';
 $('rank').innerHTML=(db.trees?proList():recommend(profile,hidden,mode)).map((m,r)=>'<div class="entry" data-id="'+m.id+'"><div class="film"><b>'+String(r+1).padStart(2,'0')+'</b>'+art(m.id)+
 '<div><strong title="'+safe(m.title)+'">'+safe(m.name)+'</strong><p>'+safe(m.sub)+'</p><small>'+m.tags.map(g=>genre[g]||g).join(' · ')+'</small></div>'+
 '<div class="actions">'+(db.trees?movement(m):'')+'<button data-why="'+m.i+'" aria-expanded="false">为什么</button><button title="隐藏此片" aria-label="隐藏此片" data-hide="'+m.i+'">−</button></div></div><div class="detail" id="d'+m.i+'" hidden>'+detail(m)+'</div></div>').join('');
 $('choices').innerHTML='';$('query').value='';
}
$('query').oninput=()=>{
 const q=$('query').value.toLowerCase().trim();
 const found=movies.filter(m=>!profile.includes(m.i)&&(String(m.id)===q||(m.name+' '+m.title).toLowerCase().includes(q))).sort((a,b)=>Number(String(b.id)===q)-Number(String(a.id)===q)||b.n-a.n).slice(0,12);
 $('choices').innerHTML=!q?'':found.map(m=>'<button data-add="'+m.i+'">'+safe(m.name)+' · '+m.id+(profile.length===5?' · 替换末项':'')+'</button>').join('')||'没有匹配，请试试英文片名。';
};
$('query').onkeydown=e=>{if(e.key==='Escape')$('choices').innerHTML='';if(e.key==='Enter')$('choices').querySelector('button')?.click();};
document.addEventListener('click',e=>{
 if(!e.target.closest('.search'))$('choices').innerHTML='';
 const el=e.target.closest('button');if(!el)return;
 const d=el.dataset;
 if(el.id==='home'||el.id==='lab'){
  const lab=el.id==='lab'; $('cinema').hidden=lab;$('bench').hidden=!lab;
  $('lab').classList.toggle('on',lab);$('home').classList.toggle('on',!lab);return;
 }
 if(d.why){let box=$('d'+d.why);box.hidden=!box.hidden;if(db.trees&&!box.hidden)box.innerHTML=proWhy(+d.why);el.setAttribute("aria-expanded",String(!box.hidden));el.textContent=box.hidden?'为什么':'收起';return;}
 if(d.preset){profile=presets[d.preset].map(byID);hidden.clear();}
 if(d.remove)profile=profile.filter(i=>i!==+d.remove);
 if(d.add){if(profile.length===5)profile.pop();profile.push(+d.add);hidden.delete(+d.add);}
 if(d.hide)hidden.add(+d.hide);
 if(el.id==='clear'){profile=[];hidden.clear();mode=0;}
 if(el.id==='restore')hidden.clear();
 if(['match','diverse','explore'].includes(el.id))mode=['match','diverse','explore'].indexOf(el.id);
 if(!profile.length&&(mode===2||db.trees))mode=0;
 render();
});

function report(){
 const s=db.stats,a=s.metrics.INT8,b=s.metrics[s.reference],p=s.paired[s.reference],v=s.validation;
 const num=x=>x.toFixed(4),pct=x=>(x*100).toFixed(2)+'%';
 const text={Popular:'热门榜',ItemCF:'ItemCF',EASE:'EASE',LightGCN:'LightGCN · 新用户',PrefixRidge:'前缀回归',Blend:'融合 FP32',INT8:'融合 INT8',MMR:'INT8 + 多样重排',Explore:'INT8 + 热度修正'};
 const intro='<div><span class="eyebrow">02 / OFFLINE BENCHMARK</span><h1>五部电影，能读懂多少偏好？</h1><p>在 '+s.test.evaluated+' 位新用户上，用前五部高分影片预测之后的高分记录。按时间划分数据，用户不跨组。评分至少为 4 星才算喜欢，截至第五部时已评分的电影都退出候选，测试不采样负例。</p><p>验证集从 '+v.trials+' 个组合中选出 '+Object.entries(v.weights).filter(x=>x[1]).map(([k,w])=>w*100+'% '+k).join(' + ')+'。每路分数先除以验证集标准差。页面展示的是量化后的排序，零偏好回退热门榜。</p></div>';
 const table='<div><h2>全片库评估 · Top 10</h2><table><tr><th>方案</th><th>NDCG ↑</th><th>召回率 ↑</th><th>命中率 ↑</th><th>片库覆盖率 ↑</th><th>类型差异 ↑</th></tr>'+Object.entries(s.metrics).map(([k,x])=>'<tr class="'+(k==='INT8'?'best':'')+'"><td>'+text[k]+'</td><td><div class="bar"><i style="width:'+x.ndcg*240+'px"></i>'+num(x.ndcg)+'</div></td><td>'+pct(x.recall)+'</td><td>'+pct(x.hit)+'</td><td>'+pct(x.coverage)+'</td><td>'+num(x.ild)+'</td></tr>').join("")+'</table><p>NDCG 对靠前的命中奖励更多。命中率统计至少命中一次的用户占比，召回率统计每位用户找回的目标比例。片库覆盖率衡量所有人的推荐合起来覆盖多少部电影，类型差异衡量单份片单的多样性。</p></div>';
 const evidence='<div><h2>提升是否稳定？</h2><p>相对验证集最强单模型 '+s.reference+'，部署版 NDCG@10 从 '+num(b.ndcg)+' 变为 '+num(a.ndcg)+'，相对变化 '+pct(a.ndcg/b.ndcg-1)+'。对同一批用户做 5,000 次配对重采样，绝对差值的 95% 区间为 ['+p.ci.map(num).join(', ')+']。其中 '+p.wins+' 人提升，'+p.losses+' 人下降，余下持平。</p>'+
 (db.repeats.length?'<table><tr><th>随机种子</th><th>LightGCN</th><th>融合 INT8</th><th>差值</th></tr>'+db.repeats.map(r=>'<tr><td>'+r.seed+'</td><td>'+num(r.graph)+'</td><td>'+num(r.int8)+'</td><td>'+num(r.paired.mean)+'</td></tr>').join('')+'</table>':'')+'</div>';
 $('bench').innerHTML=intro+table+evidence+'<div><h2>部署与取舍</h2><p>预计算每一对电影的贡献，再按行量化。参数从 '+(s.compression.fp32/1e6).toFixed(2)+' MB 缩至 '+(s.compression.int8/1e6).toFixed(2)+' MB，前十名集合平均重合 '+pct(s.compression.overlap)+'。片库扩大时，矩阵存储随电影数量平方增长。</p><p>选择“更多样”会用 MMR 贪心重排。它让片单类型更丰富，同时可能降低排序相关性。“探冷门”按训练集热度修正打分，片库覆盖率从 '+pct(a.coverage)+' 增至 '+pct(s.metrics.Explore.coverage)+'，NDCG@10 变为 '+num(s.metrics.Explore.ndcg)+'。这是首轮实验后增加的探索性分析。</p><p>历史电影数据只能反映当时的评分习惯。较少后续好评的用户更难命中，离线结果无法推断真实点击率。</p></div>';
}
if(db.trees){proStart();render();proReport();}else{render();report();}

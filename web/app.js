"use strict";
const el = id => document.getElementById(id);
const state = {catalog:null, summary:null, current:null, selected:null, sequence:0, expanded:false};
const facets = {background:"背景",method:"方法",result:"结果"};
const make = (tag,txt,cls) => {const n=document.createElement(tag);if(txt!=null)n.textContent=txt;if(cls)n.className=cls;return n};
function option(select,value,label){const n=make("option",label);n.value=value;select.append(n)}
async function json(url){const r=await fetch(url);if(!r.ok)throw Error("无法读取 "+url);return r.json()}
function status(text=""){el("status").textContent=text}
function link(parent,label,url){
  if(!url)return;
  if(/^10\.\d+\//.test(url))url="https://doi.org/"+url;
  try{const parsed=new URL(url);if(!["https:","http:"].includes(parsed.protocol))return;
    const a=make("a",label);a.href=parsed.href;a.target="_blank";a.rel="noopener noreferrer";parent.append(a)
  }catch{}
}
function view(metrics){
  el("workspace").hidden=metrics;el("metrics").hidden=!metrics;
  el("browse").setAttribute("aria-pressed",String(!metrics));el("evaluate").setAttribute("aria-pressed",String(metrics));
  if(metrics)showMetrics()
}
function chooseScope(preferred){
  const q=el("query");q.replaceChildren();
  const items=state.catalog.items.filter(i=>i.split===el("scope").value);
  for(const i of items)option(q,i.id,(i.facet?facets[i.facet]+" · ":"")+i.label);
  if(preferred && items.some(i=>i.id===preferred))q.value=preferred;
  return loadQuery()
}
async function loadQuery(){
  const seq=++state.sequence, id=el("query").value;
  try{
    const q=await json("./results/queries/"+encodeURIComponent(id)+".json");
    if(seq!==state.sequence)return;
    state.current=q;state.selected=null;state.expanded=false;
    el("topicTitle").textContent=q.label;
    el("walkDemo").hidden = q.id !== "53080736_method" || !location.pathname.startsWith("/course-evaluation/");
    el("sourceType").textContent=q.split==="demo"?"OpenAlex 检索快照 · 无人工评分":"CSFCube 已标注候选 · "+(facets[q.facet]||q.facet);
    el("poolSize").textContent=q.papers.length;el("edgeSize").textContent=q.pairs;
    renderQueryText();renderLists();status();
  }catch(e){if(seq===state.sequence)status(e.message)}
}
function renderQueryText(){
  const txt=state.current.text;
  el("queryText").textContent=!state.expanded&&txt.length>240?txt.slice(0,240)+"…":txt;
  el("readQuery").hidden=txt.length<=240;el("readQuery").textContent=state.expanded?"收起研究问题":"展开研究问题"
}
function name(m){return m==="source"?(state.current?.split==="demo"?"OpenAlex 原序":"SPECTER 原序"):state.catalog.methods[m]}
function renderLists(){
  const q=state.current;if(!q)return;
  for(const key of ["left","right"])el(key).options[0].textContent=name("source");
  const left=q.ranks[el("left").value], right=q.ranks[el("right").value];
  if(state.selected===null)state.selected=right[0];
  for(const [node,order,other] of [["leftList",left,right],["rightList",right,left]]){
    const list=el(node);list.replaceChildren();
    order.slice(0,5).forEach((idx,i)=>{
      const p=q.papers[idx], li=make("li"),b=make("button",null,"paper"+(state.selected===idx?" selected":""));
      b.type="button";b.setAttribute("aria-pressed",String(state.selected===idx));
      const body=make("span");body.append(make("strong",p.title));
      const rankOther=other.indexOf(idx)+1;
      body.append(make("small",[p.year||"年份未录入","另一列第 "+rankOther+" 名",...(p.grade!=null?["人工 "+p.grade+"/3"]:[])].join(" · "),"meta"));
      b.append(make("span",String(i+1).padStart(2,"0"),"num"),body);
      b.onclick=()=>{state.selected=idx;renderLists();el("evidence").scrollIntoView({behavior:"smooth",block:"nearest"})};
      li.append(b);list.append(li)
    })
  }renderEvidence()
}
function renderEvidence(){
  const q=state.current,i=state.selected,p=q.papers[i],box=el("evidence");box.replaceChildren();
  box.append(make("span","论文依据","tag"),make("h3",p.title));
  box.append(make("p",["无图融合第 "+(q.ranks.fusion.indexOf(i)+1)+" 名","加入引用与共同参考后第 "+(q.ranks.graph.indexOf(i)+1)+" 名",
    p.grade!=null?"人工相关性 "+p.grade+"/3":"本主题未标注"].join(" · ")));
  if(p.edges.length){
    box.append(make("strong","对该论文传入概率最多的候选"));
    const ul=make("ul");
    for(const e of p.edges){const li=make("li");li.append(document.createTextNode(e.title+" — "+[e.direct?"直接引用本篇":"",e.shared?"共同引用 "+e.shared+" 篇":""].filter(Boolean).join("；")));
      if(e.example_refs?.length){li.append(document.createTextNode("　"));link(li,"查看一篇共同参考", "https://openalex.org/"+e.example_refs[0].split("/").pop())}ul.append(li)}box.append(ul)
  }else box.append(make("p",p.connected?"这篇论文有对外连边，当前候选中没有指向它的已记录连边。":"这篇论文在候选图中没有连边，保留无图融合名次。"));
  if(p.excerpt){const d=make("details");d.append(make("summary","查看摘要摘录"),make("p",p.excerpt));box.append(d)}
  const links=make("p",null,"actions");link(links,"打开论文记录 ↗",p.url);if(q.source_url)link(links,"查看来源查询 ↗",q.source_url);box.append(links)
}
function showMetrics(){
  const box=el("metricBody");box.replaceChildren();
  if(!state.summary){box.append(make("p","正式评价尚未载入。"));return}
  const split=el("metricSplit").value,s=state.summary.splits[split],p=make("section",null,"metricPanel");
  p.append(make("h2",s.queries+" 个研究方面 · "+s.seeds+" 篇查询论文"));
  const t=make("table"),head=make("tr");
  ["排序","nDCG@5 ↑","P@5 ↑","前五高相关篇数"].forEach(v=>head.append(make("th",v)));t.append(head);
  for(const [k,v] of Object.entries(s.scores)){const tr=make("tr");[k==="source"?"SPECTER 原序":state.catalog.methods[k],v.ndcg5.toFixed(3),(v.p5*100).toFixed(1)+"%",v.hits5.toFixed(2)].forEach(value=>tr.append(make("td",value)));t.append(tr)}
  p.append(t,make("p","nDCG@5 同时考虑人工评分和位置，1 表示前五名的等级顺序达到理想。P@5 是前五篇中人工评分达到 2 或 3 的比例。"));
  p.append(make("p","完整图相对无图融合的 nDCG@5 差值为 "+(s.scores.graph.ndcg5-s.scores.fusion.ndcg5).toFixed(3)+"，按查询论文重采样的 95% 区间为 ["+s.ci_graph_minus_fusion.map(v=>v.toFixed(3)).join(", ")+"]。"));
  const actions=make("div",null,"actions");
  for(const [k,title] of [["best","查看提升最多的查询"],["worst","查看下降最多的查询"]]){const btn=make("button",title,"textBtn");btn.onclick=()=>{el("scope").value=split;el("left").value="fusion";el("right").value="graph";view(false);chooseScope(s.cases[k])};actions.append(btn)}
  p.append(actions);box.append(p)
}
async function init(){
  try{state.catalog=await json("./results/catalog.json");state.summary=await json("./results/summary.json");
    for(const method of ["left","right"])for(const [k,v] of Object.entries(state.catalog.methods))option(el(method),k,v);
    el("left").value="fusion";el("right").value="graph";el("scope").onchange=()=>chooseScope();el("query").onchange=loadQuery;
    el("left").onchange=renderLists;el("right").onchange=renderLists;el("readQuery").onclick=()=>{state.expanded=!state.expanded;renderQueryText()};
    el("browse").onclick=()=>view(false);el("evaluate").onclick=()=>view(true);el("metricSplit").onchange=showMetrics;
    const requestedId = new URLSearchParams(window.location.search).get("q");
    const items = state.catalog.items;
    const initial = items.find(item => item.id === requestedId)
      || items.find(item => item.id === "53080736_method") || items[0];
    if (initial) {
      el("scope").value = initial.split;
      await chooseScope(initial.id);
    }
  }catch(e){status(e.message)}
}
init();

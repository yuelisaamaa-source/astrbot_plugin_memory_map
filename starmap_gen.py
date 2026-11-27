# -*- coding: utf-8 -*-
"""记忆星图 + 遗忘曲线生成器

读取 AstrBot「机器人记忆」知识库（doc.db + index.faiss），产出单文件 HTML：
  · 记忆星图：1024 维向量 PCA 降到 3D，按领域着色、按召回次数定大小、按留存率定亮度
  · 遗忘曲线：艾宾浩斯 R = e^(-t/S)，S 由召回次数与记忆类型决定

用法：
  python gen_starmap.py                 # 生成到 memory_starmap.html
  python gen_starmap.py --out x.html
"""

import argparse
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

KB_DIR = Path(r"E:\QQBot\astrbot\data\knowledge_base\32c8f8fc-c28c-452e-9819-43d26bbbfeb3")
# 默认写到 WebUI 插件页面；--snapshot 额外存一份带日期的存档
WEBUI_PAGE = Path(r"E:\QQBot\astrbot\data\plugins\astrbot_plugin_memory_map\views\starmap\index.html")
SNAPSHOT_DIR = Path(r"E:\QQBot\tools\snapshots")

# 遗忘曲线参数：S（记忆稳定度，单位天）= BASE * (1 + K*ln(1+召回次数)) * 领域系数
BASE_STABILITY = 2.2
RECALL_GAIN = 0.55
DOMAIN_FACTOR = {
    "preferences": 1.6,   # 偏好/称呼这类，忘得慢
    "facts": 1.5,
    "context": 1.2,
    "events": 0.8,        # 一次性事件，忘得快
}
# 历史数据里混进过单数「preference」，统一归一
DOMAIN_ALIAS = {"preference": "preferences"}
DOMAIN_COLOR = {
    "preferences": "#6fd6ff",
    "context": "#b78cff",
    "facts": "#7dffb0",
    "events": "#ffc857",
}
DOMAIN_LABEL = {
    "preferences": "偏好",
    "context": "情境",
    "facts": "事实",
    "events": "事件",
}


def parse_dt(value):
    if not value:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = datetime.strptime(str(value)[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def load_vectors(index_path):
    """IndexIDMap 的 reconstruct 不可用，改从子索引 reconstruct_n 批量取。"""
    idx = faiss.read_index(str(index_path))
    sub = faiss.downcast_index(idx.index) if hasattr(idx, "index") else idx
    n, d = sub.ntotal, sub.d
    if hasattr(sub, "xb"):
        mat = faiss.vector_to_array(sub.xb).reshape(n, d).astype(np.float32)
    else:
        mat = np.asarray(sub.reconstruct_n(0, n), dtype=np.float32).reshape(n, d)
    if hasattr(idx, "id_map"):
        ids = faiss.vector_to_array(idx.id_map).astype(np.int64)
    else:
        ids = np.arange(n)
    return {int(i): mat[p] for p, i in enumerate(ids)}


def reduce_to_3d(matrix):
    """PCA（SVD）降到 3D，再归一化到 [-1, 1]，保证三个轴等权。"""
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:3].T
    scale = np.abs(coords).max(axis=0)
    scale[scale == 0] = 1.0
    return coords / scale


def retention(meta, now):
    """艾宾浩斯留存率 R = e^(-t/S)。"""
    created = parse_dt(meta.get("created_at")) or now
    last = parse_dt(meta.get("last_recalled_at")) or created
    days = max((now - last).total_seconds() / 86400.0, 0.0)
    rc = int(meta.get("recall_count") or 0)
    dom = DOMAIN_ALIAS.get(meta.get("domain") or "context", meta.get("domain") or "context")
    stability = BASE_STABILITY * (1 + RECALL_GAIN * math.log1p(rc)) * DOMAIN_FACTOR.get(dom, 1.0)
    return math.exp(-days / stability), days, stability


def build_payload(kb_dir):
    con = sqlite3.connect(kb_dir / "doc.db")
    rows = con.execute("SELECT id, text, metadata, created_at FROM documents").fetchall()
    con.close()

    vectors = load_vectors(kb_dir / "index.faiss")
    now = datetime.now(timezone.utc)

    nodes, missing_vec = [], 0
    for rid, text, meta_raw, created in rows:
        meta = json.loads(meta_raw) if isinstance(meta_raw, str) else (meta_raw or {})
        vec = vectors.get(int(rid))
        if vec is None:
            missing_vec += 1

        body = text or ""
        if "memory:" in body:
            body = body.split("memory:", 1)[1]
        body = body.split("recall_when:")[0].strip().replace("\n", " ")

        topics = ""
        if "topics:" in (text or ""):
            topics = text.split("topics:", 1)[1].split("\n")[0].strip()

        r, days, stab = retention(meta, now)
        half = stab * math.log(2)
        dom = DOMAIN_ALIAS.get(meta.get("domain") or "context", meta.get("domain") or "context")
        nodes.append({
            "id": int(rid),
            "v": vec.astype(np.float32) if vec is not None else None,
            "dom": dom,
            "rc": int(meta.get("recall_count") or 0),
            "dep": bool(meta.get("deprecated")),
            "r": round(r, 4),
            "d": round(days, 2),
            "s": round(stab, 2),
            "h": round(half, 2),
            "t": body[:160],
            "tags": topics[:80],
            "own": str(meta.get("owner_user_id") or "")[:32],
        })

    with_vec = [n for n in nodes if n["v"] is not None]
    if with_vec:
        mat = np.vstack([n["v"] for n in with_vec])
        coords = reduce_to_3d(mat)
        for n, c in zip(with_vec, coords):
            n["x"], n["y"], n["z"] = (round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4))
            n["proj"] = True
    for n in nodes:
        n.pop("v", None)
        n.setdefault("x", 0.0)
        n.setdefault("y", 0.0)
        n.setdefault("z", 0.0)
        n.setdefault("proj", False)

    stats = {
        "total": len(nodes),
        "projected": len(with_vec),
        "missing_vec": missing_vec,
        "deprecated": sum(1 for n in nodes if n["dep"]),
        "avg_r": round(sum(n["r"] for n in nodes) / max(len(nodes), 1), 3),
        "avg_half": round(sum(n["h"] for n in nodes) / max(len(nodes), 1), 1),
        "fragile": sum(1 for n in nodes if n["h"] < 3 and not n["dep"]),
        "faded": sum(1 for n in nodes if n["r"] < 0.3),
        "never": sum(1 for n in nodes if n["rc"] == 0),
        "max_rc": max((n["rc"] for n in nodes), default=0),
        "domains": {k: sum(1 for n in nodes if n["dom"] == k) for k in DOMAIN_FACTOR},
        "generated": now.astimezone().strftime("%Y-%m-%d %H:%M"),
    }
    return {"nodes": nodes, "stats": stats,
            "colors": DOMAIN_COLOR, "labels": DOMAIN_LABEL}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>记忆星图 · 遗忘曲线</title>
<style>
  :root{
    --bg:#070a13; --panel:rgba(18,24,38,.72); --line:rgba(120,170,255,.14);
    --text:#e6ecff; --dim:#7f8db3; --accent:#6fd6ff;
  }
  *{box-sizing:border-box}
  html,body{height:100%;margin:0}
  body{
    background:
      radial-gradient(1200px 800px at 30% -10%,#131b33 0%,#080b14 55%,#05070d 100%);
    color:var(--text);font:14px/1.6 "Microsoft YaHei","PingFang SC",system-ui,sans-serif;
    overflow:hidden;
  }
  header{
    display:flex;align-items:center;gap:18px;padding:16px 26px 12px;
    border-bottom:1px solid var(--line);
    background:linear-gradient(180deg,rgba(18,24,38,.35),rgba(18,24,38,0));
  }
  h1{font-size:17px;font-weight:600;margin:0;letter-spacing:.5px;white-space:nowrap}
  h1 span{color:var(--accent);text-shadow:0 0 12px rgba(111,214,255,.5)}
  .sub{color:var(--dim);font-size:12px;white-space:nowrap}
  .stats{display:flex;gap:26px;margin-left:auto}
  .stat{text-align:right}
  .stat b{display:block;font-size:17px;font-weight:600;font-variant-numeric:tabular-nums;text-shadow:0 0 10px rgba(120,170,255,.35)}
  .stat i{font-style:normal;color:var(--dim);font-size:11px}
  main{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(360px,.95fr);height:calc(100% - 66px)}
  #stage{position:relative;overflow:hidden;background:radial-gradient(900px 700px at 50% 45%,rgba(30,45,80,.28),transparent 70%)}
  #stars{display:block;width:100%;height:100%;cursor:grab}
  #stars.drag{cursor:grabbing}
  .legend{position:absolute;left:22px;bottom:18px;display:flex;gap:14px;font-size:12px;color:var(--dim);flex-wrap:wrap}
  .legend span{cursor:pointer;padding:3px 8px;border-radius:7px;transition:.15s;display:inline-flex;align-items:center;background:rgba(12,17,30,.45);backdrop-filter:blur(4px)}
  .legend span:hover{background:rgba(30,44,74,.6)}
  .legend i{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:6px;box-shadow:0 0 6px currentColor}
  .hint{position:absolute;right:22px;bottom:18px;font-size:11px;color:#4d5a7a;pointer-events:none}
  .tbar{position:absolute;right:16px;top:14px;display:flex;gap:6px}
  #refresh,#toggleLinks,#resetView{
    width:32px;height:32px;border-radius:9px;
    background:rgba(20,28,46,.82);border:1px solid rgba(120,170,255,.25);color:#9fc6ff;
    font-size:15px;line-height:1;cursor:pointer;transition:.15s;backdrop-filter:blur(6px);
  }
  #refresh:hover,#toggleLinks:hover,#resetView:hover{background:rgba(40,58,92,.92);color:#fff;border-color:rgba(120,170,255,.5)}
  #refresh:disabled{opacity:.65;cursor:default}
  #refresh.spin{animation:spin .8s linear infinite}
  #toggleLinks.off{opacity:.55;border-color:rgba(120,170,255,.15)}
  @keyframes spin{to{transform:rotate(360deg)}}
  #tip{
    position:absolute;pointer-events:none;max-width:340px;padding:10px 12px;border-radius:10px;
    background:rgba(10,15,26,.93);border:1px solid rgba(120,170,255,.28);
    box-shadow:0 8px 30px rgba(0,0,0,.55);font-size:12px;line-height:1.55;
    opacity:0;transition:opacity .12s;z-index:5;
  }
  #tip b{color:var(--accent);font-weight:600}
  #tip .m{color:#c9d6f5;margin-bottom:4px}
  #tip .k{color:var(--dim)}
  .controls{
    display:flex;align-items:center;gap:8px;margin-left:auto;
  }
  #search{
    background:rgba(18,24,38,.8);border:1px solid rgba(120,170,255,.22);color:var(--text);
    border-radius:8px;padding:5px 10px;font-size:12px;width:150px;outline:none;transition:.15s;
  }
  #search:focus{border-color:rgba(120,170,255,.55);box-shadow:0 0 0 3px rgba(120,170,255,.12)}
  .chip{
    padding:4px 10px;border-radius:8px;font-size:12px;cursor:pointer;user-select:none;
    border:1px solid rgba(120,170,255,.22);background:rgba(18,24,38,.6);color:var(--dim);
    transition:.12s;
  }
  .chip:hover{color:var(--text);border-color:rgba(120,170,255,.5)}
  .chip.on{background:rgba(70,120,210,.28);color:#cfe0ff;border-color:rgba(120,170,255,.6)}
  .chip.dep-on{background:rgba(210,90,90,.22);color:#ffc9c9;border-color:rgba(255,130,130,.5)}
  aside{padding:14px 22px 18px;overflow-y:auto;border-left:1px solid var(--line)}
  .card{margin-bottom:18px}
  .card h2{font-size:12px;font-weight:600;color:var(--dim);letter-spacing:1px;margin:0 0 10px}
  #curve{width:100%;height:216px;display:block}
  .row{display:flex;justify-content:space-between;font-size:12px;padding:7px 0;border-bottom:1px dashed rgba(120,170,255,.1)}
  .row:last-child{border-bottom:none}
  .row .txt{color:#c2cee9;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding-right:10px}
  .row .val{color:#ff8f8f;font-variant-numeric:tabular-nums}
  .bar{height:3px;border-radius:2px;background:rgba(120,170,255,.07);overflow:hidden;margin:2px 0 8px}
  .bar>i{display:block;height:100%;border-radius:2px}
  ::-webkit-scrollbar{width:8px}
  ::-webkit-scrollbar-thumb{background:rgba(120,170,255,.18);border-radius:4px}
</style>
</head>
<body>
<header>
  <h1>记忆<span>星图</span> · 遗忘曲线</h1>
  <span class="sub" id="sub"></span>
  <div class="controls">
    <input id="search" type="text" placeholder="搜索记忆…">
    <span class="chip" id="chkDep" title="显示/隐藏已废弃记忆">废弃 <span id="depCount"></span></span>
  </div>
  <div class="stats" id="stats"></div>
</header>
<main>
  <div id="stage">
    <canvas id="stars"></canvas>
    <div class="tbar">
      <button id="resetView" title="重置视角">⟲</button>
      <button id="toggleLinks" title="显示/隐藏连线">◈</button>
      <button id="refresh" title="按最新记忆重算">↻</button>
    </div>
    <div class="legend" id="legend"></div>
    <div class="hint">拖拽旋转 · 滚轮缩放 · 悬停高亮关联</div>
    <div id="tip"></div>
  </div>
  <aside>
    <div class="card">
      <h2>遗忘曲线 · 停止召回后 R = e<sup>-t/S</sup></h2>
      <canvas id="curve"></canvas>
    </div>
    <div class="card">
      <h2>最容易忘的记忆（半衰期）</h2>
      <div id="danger"></div>
    </div>
    <div class="card">
      <h2>刻得最深的记忆</h2>
      <div id="stable"></div>
    </div>
  </aside>
</main>
<script>
const DATA = __DATA__;
const NODES = DATA.nodes, ST = DATA.stats;

/* ---------- 头部 ---------- */
document.getElementById('sub').textContent =
  `${ST.total} 条 · 生成于 ${ST.generated} · 平均留存 ${(ST.avg_r*100).toFixed(0)}%`;
document.getElementById('stats').innerHTML = [
  ['平均半衰期', ST.avg_half + ' 天', '#6fd6ff'],
  ['脆弱记忆', ST.fragile, '#ffb347'],
  ['平均留存', (ST.avg_r*100).toFixed(0) + '%', '#7dffb0'],
  ['最高召回', ST.max_rc, '#b78cff'],
].map(([k,v,c]) => `<div class="stat"><b style="color:${c}">${v}</b><i>${k}</i></div>`).join('');
document.getElementById('legend').innerHTML = Object.keys(DATA.labels)
  .map(k => `<span data-dom="${k}"><i style="background:${DATA.colors[k]}"></i>${DATA.labels[k]} ${ST.domains[k]||0}</span>`).join('');

/* ---------- 筛选状态 ---------- */
let showDep = false, filterDom = null, query = '';
function matchesQuery(n){
  if(!query) return true;
  return (n.t||'').includes(query) || (n.tags||'').includes(query);
}
// 领域/废弃过滤是「硬过滤」；搜索关键词是「软压暗」（不命中的仍显示但变暗）
function baseSet(){
  return NODES.filter(n =>
    (showDep || !n.dep) &&
    (!filterDom || n.dom === filterDom)
  );
}
document.getElementById('depCount').textContent = ST.deprecated || 0;
document.getElementById('chkDep').addEventListener('click', () => {
  showDep = !showDep;
  document.getElementById('chkDep').classList.toggle('dep-on', showDep);
  requestAnimationFrame(draw);
});
document.getElementById('search').addEventListener('input', e => {
  query = e.target.value.trim();
  requestAnimationFrame(draw);
});
document.getElementById('legend').addEventListener('click', e => {
  const s = e.target.closest('span[data-dom]'); if(!s) return;
  const dom = s.dataset.dom;
  filterDom = (filterDom === dom) ? null : dom;
  [...document.querySelectorAll('#legend span[data-dom]')].forEach(el=>{
    el.style.opacity = (filterDom && filterDom !== el.dataset.dom) ? 0.35 : 1;
  });
  requestAnimationFrame(draw);
});

/* ---------- 星图 ---------- */
const cv = document.getElementById('stars'), ctx = cv.getContext('2d');
const tip = document.getElementById('tip');
let W=0, H=0, DPR=Math.min(devicePixelRatio||1, 2);
let yaw=0.6, pitch=-0.22, zoom=1, auto=true, drag=null;
let showLinks = true;
const pts = NODES.filter(n => n.proj);
const actPts = () => baseSet().filter(n => n.proj);

// 连线预计算：每颗星同领域最近 2 邻居（在 3D 语义空间里算，而非屏幕空间，
// 这样旋转时连线关系保持稳定，不会每帧跳变）
const LINKS = (() => {
  const byDom = {};
  pts.forEach(p => (byDom[p.dom] ||= []).push(p));
  const links = [];
  for(const dom in byDom){
    const arr = byDom[dom];
    for(const a of arr){
      const near = arr
        .filter(b => b !== a)
        .map(b => ({b, d3:(a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2}))
        .sort((u,v)=>u.d3-v.d3).slice(0,2);
      for(const {b} of near) links.push([a, b]);
    }
  }
  return links;
})();
// 邻接表：id -> 相连节点的 set
const ADJ = {};
LINKS.forEach(([a,b]) => { (ADJ[a.id] ||= new Set()).add(b.id); (ADJ[b.id] ||= new Set()).add(a.id); });

function resize(){
  const r = cv.getBoundingClientRect();
  W = r.width; H = r.height;
  cv.width = W*DPR; cv.height = H*DPR;
  ctx.setTransform(DPR,0,0,DPR,0,0);
}
addEventListener('resize', resize);

function project(p){
  const cy=Math.cos(yaw), sy=Math.sin(yaw);
  let x = p.x*cy - p.z*sy;
  let z = p.x*sy + p.z*cy;
  const cx=Math.cos(pitch), sx=Math.sin(pitch);
  let y = p.y*cx - z*sx;
  z = p.y*sx + z*cx;
  const f = 2.9, d = 3.4;
  const k = (f/(d - z*0.85)) * Math.min(W,H) * 0.46 * zoom;
  return {sx: W/2 + x*k, sy: H/2 + y*k, z, k};
}

function draw(){
  ctx.clearRect(0,0,W,H);
  if(!W){ requestAnimationFrame(draw); return; }
  const cur = actPts();
  const proj = cur.map(p => ({p, ...project(p)}));
  const hoverId = hover ? hover.id : null;
  const hasQuery = !!query;

  // 连线（可开关）
  if(showLinks){
    ctx.lineWidth = 0.6;
    const linkSet = new Set();
    LINKS.forEach(([a,b]) => { linkSet.add(a.id + '|' + b.id); });
    for(const [a, b] of LINKS){
      const pa = proj.find(q => q.p === a), pb = proj.find(q => q.p === b);
      if(!pa || !pb) continue;
      const dd = (pa.sx-pb.sx)**2 + (pa.sy-pb.sy)**2;
      if(dd > (Math.min(W,H)*0.34)**2) continue;
      // 悬停高亮：只亮与 hover 相连的线
      let alpha;
      if(hoverId){
        const linked = (a.id === hoverId || b.id === hoverId);
        alpha = linked ? 0.55 : 0.03;
      } else {
        alpha = 0.05 + 0.16*Math.min(a.r, b.r);
      }
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = DATA.colors[a.dom] || '#8fa6d8';
      ctx.beginPath(); ctx.moveTo(pa.sx,pa.sy); ctx.lineTo(pb.sx,pb.sy); ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;

  // 星星（远的先画）：亮度 = 记忆强度；新近度用外层微光半径表达
  proj.sort((a,b)=>a.z-b.z);
  const maxH = Math.max(...cur.map(p=>p.h), 1);
  const maxD = Math.max(...cur.map(p=>p.d), 1);
  const hoverAdj = hoverId ? (ADJ[hoverId] || new Set()) : null;

  for(const q of proj){
    const {p, sx, sy, k} = q;
    const size = (1.6 + Math.log1p(p.rc)*0.62) * (0.55 + 0.45*zoom);
    // 亮度：半衰期（记忆强度）
    let bright = 0.16 + 0.84*Math.min(1, Math.log1p(p.h)/Math.log1p(maxH));
    // 新近度：越新（d 越小）越带一层冷白微光
    const recency = Math.max(0, 1 - p.d / maxD);
    const glowR = size * (2.4 + recency * 2.2);

    // 悬停高亮：只亮 hover 及其邻接，其余压暗
    if(hoverId && !hoverAdj.has(p.id) && p.id !== hoverId){
      bright *= 0.10;
    }
    // 搜索：不命中的压暗（软过滤）
    if(hasQuery && !matchesQuery(p)){
      bright *= 0.08;
    }
    if(p.dep) bright *= 0.25;

    const col = DATA.colors[p.dom] || '#8fa6d8';
    ctx.globalAlpha = Math.max(bright, 0.02);
    const g = ctx.createRadialGradient(sx, sy, 0, sx, sy, glowR);
    g.addColorStop(0, col); g.addColorStop(0.32, col);
    g.addColorStop(0.6, col + '55'); g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(sx, sy, glowR, 0, 6.2832); ctx.fill();
    // 白色核心
    ctx.fillStyle = '#fff';
    ctx.globalAlpha = Math.min(bright*0.9, 0.95);
    ctx.beginPath(); ctx.arc(sx, sy, Math.max(size*0.42, 0.7), 0, 6.2832); ctx.fill();
  }
  ctx.globalAlpha = 1;
  if(auto && !drag){ yaw += 0.0016; }

  // 悬停提示
  if(hover){
    const q = proj.find(q => q.p === hover);
    if(q){
      tip.style.opacity = 1;
      tip.style.left = Math.min(Math.max(q.sx+14, 8), W-350) + 'px';
      tip.style.top  = Math.min(Math.max(q.sy-10, 8), H-140) + 'px';
    }
  } else tip.style.opacity = 0;

  requestAnimationFrame(draw);
}

let hover = null;
cv.addEventListener('pointermove', e => {
  const r = cv.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  if(drag){ yaw += (mx - drag.x)*0.006; pitch += (my - drag.y)*0.005; drag = {x:mx,y:my}; return; }
  let best = null, bd = 18*18;
  for(const p of actPts()){
    const q = project(p);
    const dd = (q.sx-mx)**2 + (q.sy-my)**2;
    if(dd < bd){ bd = dd; best = p; }
  }
  hover = best;
  if(best){
    const dom = DATA.labels[best.dom] || best.dom;
    const depTag = best.dep ? '<span style="color:#ff9f9f">【已废弃】</span> ' : '';
    tip.innerHTML = `<div class="m">${depTag}${best.t || '(无正文)'}</div>
      <div class="k">${dom} · 召回 ${best.rc} 次 · ${best.d} 天前 · 留存 <b>${(best.r*100).toFixed(0)}%</b> · 半衰期 <b>${best.h} 天</b></div>
      ${best.tags ? `<div class="k">${best.tags}</div>` : ''}`;
  }
});
cv.addEventListener('pointerdown', e => { drag = {x:e.clientX, y:e.clientY}; cv.classList.add('drag'); auto=false; });
addEventListener('pointerup', () => { drag = null; cv.classList.remove('drag'); });
cv.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.min(2.6, Math.max(0.45, zoom * (e.deltaY>0?0.92:1.08))); }, {passive:false});

// 连线开关 / 重置视角
document.getElementById('toggleLinks').addEventListener('click', () => {
  showLinks = !showLinks;
  document.getElementById('toggleLinks').classList.toggle('off', !showLinks);
});
document.getElementById('resetView').addEventListener('click', () => {
  yaw = 0.6; pitch = -0.22; zoom = 1; auto = true;
});

/* ---------- 遗忘曲线 ---------- */
const cc = document.getElementById('curve'), cx2 = cc.getContext('2d');
function drawCurve(){
  const r = cc.getBoundingClientRect();
  const w = r.width, h = r.height;
  cc.width = w*DPR; cc.height = h*DPR;
  cx2.setTransform(DPR,0,0,DPR,0,0);
  cx2.clearRect(0,0,w,h);
  const pad = {l:38, r:12, t:26, b:22};
  const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
  const maxD = Math.max(7, Math.ceil(Math.max(...NODES.map(n=>n.d), 1) / 7) * 7);
  const X = d => pad.l + (d/maxD)*iw;
  const Y = v => pad.t + (1-v)*ih;

  // 危险区
  cx2.fillStyle = 'rgba(255,120,120,.06)';
  cx2.fillRect(pad.l, Y(0.3), iw, haf(0.3));
  function haf(v){ return Y(0) - Y(v); }

  // 网格
  cx2.strokeStyle = 'rgba(120,170,255,.10)'; cx2.lineWidth = 1;
  [0,0.25,0.5,0.75,1].forEach(v => { cx2.beginPath(); cx2.moveTo(pad.l, Y(v)); cx2.lineTo(w-pad.r, Y(v)); cx2.stroke(); });
  for(let d=0; d<=maxD; d+=Math.max(1, Math.round(maxD/5))){ cx2.beginPath(); cx2.moveTo(X(d), pad.t); cx2.lineTo(X(d), h-pad.b); cx2.stroke(); }

  // 理论曲线
  const curves = [
    {S:3,  c:'#ffb347', n:'弱记 S=3d'},
    {S:10, c:'#6fd6ff', n:'常忆 S=10d'},
    {S:30, c:'#b78cff', n:'熟记 S=30d'},
    {S:90, c:'#7dffb0', n:'刻痕 S=90d'},
  ];
  curves.forEach(({S,c}) => {
    cx2.strokeStyle = c; cx2.globalAlpha = .55; cx2.lineWidth = 1.4; cx2.beginPath();
    for(let d=0; d<=maxD; d+=0.4){
      const v = Math.exp(-d/S);
      d===0 ? cx2.moveTo(X(d), Y(v)) : cx2.lineTo(X(d), Y(v));
    }
    cx2.stroke(); cx2.globalAlpha = 1;
  });

  // 实际散点
  NODES.forEach(n => {
    if(n.d > maxD) return;
    cx2.fillStyle = DATA.colors[n.dom] || '#8fa6d8';
    cx2.globalAlpha = n.dep ? .18 : .78;
    cx2.beginPath(); cx2.arc(X(n.d), Y(n.r), 2.1, 0, 6.2832); cx2.fill();
  });
  cx2.globalAlpha = 1;

  // 轴标
  cx2.fillStyle = '#5d6c8f'; cx2.font = '9px system-ui';
  cx2.fillText('0', 22, Y(0)+3); cx2.fillText('50%', 16, Y(.5)+3); cx2.fillText('100%', 9, Y(1)+3);
  cx2.fillText('天', w-16, h-6);
  // 图例（顶部一行，超出换行）
  let lx = pad.l, ly = 12;
  cx2.font = '9px system-ui';
  curves.forEach(({c,n}) => {
    const tw = cx2.measureText(n).width;
    if(lx + tw + 16 > w - pad.r){ lx = pad.l; ly += 13; }
    cx2.fillStyle = c; cx2.globalAlpha=.9; cx2.fillRect(lx, ly-6, 7, 2.5); cx2.globalAlpha=1;
    cx2.fillStyle = '#6b7a9e'; cx2.fillText(n, lx+10, ly-2);
    lx += tw + 26;
  });

  // 悬停十字线读数
  cc._meta = {pad, iw, X, Y, maxD};
}

function curveHover(e){
  const m = cc._meta; if(!m) return;
  const r = cc.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  if(mx < m.pad.l || mx > m.pad.l + m.iw) return;
  const days = ((mx - m.pad.l) / m.iw) * m.maxD;
  // 找到离鼠标最近的记忆点
  let best = null, bd = 16*16;
  for(const n of NODES){
    if(n.d > m.maxD) continue;
    const px = m.X(n.d), py = m.Y(n.r);
    const dd = (px-mx)**2 + (py-my)**2;
    if(dd < bd){ bd = dd; best = n; }
  }
  if(best){
    tip.style.opacity = 1;
    tip.style.left = Math.min(Math.max(mx+14, 8), W-350) + 'px';
    tip.style.top  = Math.min(Math.max(my-10, 8), H-140) + 'px';
    const dom = DATA.labels[best.dom] || best.dom;
    tip.innerHTML = `<div class="m">${best.t || '(无正文)'}</div>
      <div class="k">${dom} · 停用 ${best.d} 天 → 留存 <b>${(best.r*100).toFixed(0)}%</b></div>`;
  }
}
cc.addEventListener('pointermove', curveHover);

/* ---------- 列表 ---------- */
function rows(list, cls, maxH){
  return list.map(n => `<div class="row">
      <span class="txt" title="${(n.t||'').replace(/"/g,'&quot;')}">${n.t || '(无正文)'}</span>
      <span class="val" style="color:${cls}">${n.h.toFixed(1)} 天</span>
    </div>
    <div class="bar"><i style="width:${Math.max(3,(n.h/maxH)*100).toFixed(0)}%;background:${DATA.colors[n.dom]}"></i></div>`).join('');
}
const alive = NODES.filter(n => !n.dep);
const maxH = Math.max(...alive.map(n=>n.h), 1);
document.getElementById('danger').innerHTML =
  rows([...alive].sort((a,b)=>a.h-b.h).slice(0,8), '#ff9f9f', maxH);
document.getElementById('stable').innerHTML =
  rows([...alive].sort((a,b)=>b.h-a.h).slice(0,6), '#7dffb0', maxH);

resize(); requestAnimationFrame(draw);
setTimeout(()=>{ drawCurve(); }, 60);

/* ---------- 重新生成 ---------- */
(() => {
  const b = document.getElementById('refresh');
  if(location.protocol === 'file:'){ b.style.display = 'none'; return; }   // 本地打开时没有接口
  b.addEventListener('click', async () => {
    b.disabled = true; b.classList.add('spin');
    try{
      const r = await fetch('/api/v1/plugins/extensions/astrbot_plugin_memory_map/rebuild',
                            { method:'POST', credentials:'same-origin' });
      const d = await r.json();
      if(!d || d.status !== 'ok') throw new Error((d && d.message) || '刷新失败');
      b.classList.remove('spin'); b.textContent = '✓';
      setTimeout(()=>location.reload(), 400);
    }catch(err){
      console.warn('[starmap]', err);
      b.classList.remove('spin'); b.textContent = '!'; b.disabled = false;
      setTimeout(()=>{ b.textContent = '↻'; }, 1800);
    }
  });
})();
addEventListener('resize', ()=>setTimeout(drawCurve, 60));
</script>
</body>
</html>
"""


def render_html(kb_dir=None):
    """生成 HTML 文本，供插件页面刷新接口复用。返回 (html, stats)。"""
    payload = build_payload(Path(kb_dir) if kb_dir else KB_DIR)
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    return html, payload["stats"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="输出路径（默认写 WebUI 插件页面）")
    ap.add_argument("--snapshot", action="store_true", help="额外存一份带日期的存档")
    args = ap.parse_args()

    html, st = render_html()

    targets = [Path(args.out)] if args.out else [WEBUI_PAGE]
    if args.snapshot:
        targets.append(SNAPSHOT_DIR / f"{datetime.now():%Y-%m-%d}.html")

    for out in targets:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
        print(f"已生成 {out}  ({out.stat().st_size/1024:.0f} KB)")

    print(f"  记忆 {st['total']} 条 | 有向量 {st['projected']} | 平均留存 {st['avg_r']*100:.0f}%")
    print(f"  平均半衰期 {st['avg_half']} 天 | 脆弱(<3天) {st['fragile']} | 留存<30% {st['faded']} | 从未召回 {st['never']}")


if __name__ == "__main__":
    main()

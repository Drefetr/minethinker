// SPDX-License-Identifier: MIT
"use strict";

const el = id => document.getElementById(id);
const fmt = n => n.toLocaleString("en-US");
const pct = (fraction, digits = 2) => (100 * fraction).toFixed(digits) + "%";
const signed = (value, digits) => (value > 0 ? "+" : value < 0 ? "−" : "") + Math.abs(value).toFixed(digits);
const icon = name => `<svg class="icon" aria-hidden="true"><use href="#${name}"/></svg>`;
const column = i => (i < 26 ? "" : "A") + String.fromCharCode(65 + i % 26);
const coord = i => column(i % 30) + (1 + Math.floor(i / 30));
const matrix = values => Array.from({length: 16}, (_, i) => values.slice(i * 30, i * 30 + 30));
const fixed = n => n.toFixed(3).replace("-", "−");
const board = el("board");
const viewport = el("viewport");
const cases = [...evidence.games, ...evidence.endgames];
const exact = item => "layouts" in item;
const fragment = item => exact(item) ? `endgame-${item.game}-${item.turn}` : `game-${item.index + 1}`;
const lastCase = {live: 0, exact: cases.indexOf(evidence.endgames[2])};
let current, item, isExact, safety, ranks, order, mines, layer = "moves", revealed = false, pinned = 0;

function save(filename, text, type) {
  const anchor = document.createElement("a");
  const url = URL.createObjectURL(new Blob([text], {type}));
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

// Offline links point to the files in the checkout.
if (location.protocol !== "file:") {
  const repo = "https://github.com/Drefetr/minethinker";
  el("repo").href = repo;
  el("reference").href = repo + "/blob/main/REFERENCE.md";
  el("license").href = repo + "/blob/main/LICENSE";
}

function choices() {
  for (const [label, positions] of [["Mine Thinker vs Hill", evidence.games], ["Exact search vs Hill", evidence.endgames]]) {
    const group = document.createElement("optgroup");
    group.label = label;
    positions.forEach((row, i) => {
      const id = exact(row) ? `Game ${row.game}, turn ${row.turn}` : `Game ${fmt(row.index + 1)}`;
      group.append(new Option(`${i + 1}. ${id} · ${row.moves.map(coord).join(" or ")}`, cases.indexOf(row)));
    });
    el("position").append(group);
  }
}

function setPosition(index, updateURL = true) {
  current = index;
  item = cases[current];
  isExact = exact(item);
  const type = isExact ? "exact" : "live";
  lastCase[type] = index;
  for (const button of el("case-type").children)
    button.setAttribute("aria-pressed", button.dataset.type === type);
  revealed = false;
  pinned = item.moves[0];
  el("position").value = index;
  const collection = isExact ? evidence.endgames : evidence.games;
  const count = String(collection.indexOf(item) + 1).padStart(2, "0");
  el("progress").textContent = `${isExact ? "Endgame" : "Position"} ${count} of ${collection.length}`;
  el("lead").textContent = isExact
    ? "Simulated endgames compare Hill’s move with exact search. These cases use no neural scores."
    : "Mine Thinker 196-M and Hill 4:1 chose different cells on the same visible board.";
  el("layers").hidden = isExact;
  el("guide").textContent = isExact
    ? "Dots mark flags. Each count assumes optimal play after the first click."
    : "Select a cell to inspect it. Mine Thinker supplies the estimates for both moves.";
  if (!isExact) {
    let hidden = 0;
    safety = Array.from(item.view, v => v === "-" ? item.safety[hidden++] : 1);
    order = Object.keys(item.scores).map(Number).sort((a,b) => item.scores[b] - item.scores[a] || a-b);
    ranks = new Map(order.map((key, i) => [key, i + 1]));
    mines = new Set(item.mines);
  }
  if (updateURL) history.replaceState(null, "", "#" + fragment(item));
  setZoom(false);
  compare();
  draw();
}

function compare() {
  const [a,b] = item.moves;
  const open = item.view.replace(/[-F]/g, "").length;
  const game = isExact ? `Game ${item.game} · Turn ${item.turn}` : `Game ${fmt(item.index + 1)}`;
  el("game-meta").textContent = `${game} · ${open} of 381 open`;
  let title, description, rows;
  if (isExact) {
    title = "Which move wins more?";
    description = `The clues and flags allow ${fmt(item.layouts)} layouts. Compare how many can be won after opening ${coord(a)} or ${coord(b)}.`;
    rows = [["Layouts won", ...item.wins.map(fmt)], ["Win rate", ...item.wins.map(n => pct(n / item.layouts))]];
  } else {
    const gap = safety[a] - safety[b];
    const lead = fixed(item.scores[a] - item.scores[b]);
    if (gap === 0) {
      title = "A tie on safety";
      description = `Both cells look equally safe. Mine Thinker ranks ${coord(a)} above ${coord(b)} by ${lead} points.`;
    } else if (gap < 0) {
      title = "The riskier move";
      description = `${coord(b)} looks safer by ${(-100 * gap).toFixed(2)} percentage points. The network still prefers ${coord(a)}.`;
    } else {
      title = "The safer move";
      description = `Mine Thinker gives ${coord(a)} both the higher safety estimate and the higher score. Hill chooses ${coord(b)}.`;
    }
    rows = [["Safety", pct(safety[a]), pct(safety[b])], ["Model score", fixed(item.scores[a]), fixed(item.scores[b])],
      ["Model rank", ...item.moves.map(c => `${ranks.get(c)} of ${order.length}`)]];
  }
  el("story").textContent = title;
  el("description").textContent = description;
  const names = [isExact ? "Exact search" : "Mine Thinker", "Hill 4:1"];
  const columns = item.moves.map((cell,i) =>
    `<th scope="col"><button class="choice ${i ? "other" : "first"}" data-cell="${cell}" aria-label="Inspect ${names[i]} at ${coord(cell)}">
     <b><i>${i ? "H" : isExact ? "X" : "M"}</i>${coord(cell)}</b>${names[i]}</button></th>`);
  el("comparison").innerHTML = `<table aria-label="Move comparison"><thead><tr><th scope="col">Move</th>${columns.join("")}</tr></thead>
    <tbody>${rows.map(([label,one,two]) => `<tr><th scope="row">${label}</th><td>${one}</td><td>${two}</td></tr>`).join("")}</tbody></table>`;
  el("comparison").querySelectorAll("button").forEach(button => button.onclick = () => selectCell(+button.dataset.cell, true));
  el("reveal").hidden = isExact;
  el("reveal").setAttribute("aria-expanded", revealed);
  el("reveal").innerHTML = icon("eye") + (revealed ? "Hide outcome" : "Reveal outcome");
  let result = "Safety estimates apply to the next click. Scores rank moves on this board.";
  if (isExact) {
    const extra = item.wins[0] - item.wins[1];
    result = `<strong>${fmt(extra)} more winning layouts</strong> after ${coord(a)}, a gain of ${(100 * extra/item.layouts).toFixed(2)} percentage points.`;
  } else if (revealed) {
    const winner = item.won[0] === item.won[1] ? (item.won[0] ? "Both players won." : "Both players lost.")
      : item.won[0] ? "Only Mine Thinker won." : "Only Hill won.";
    const click = mines.has(a) === mines.has(b) ? (mines.has(a) ? "Both moves hit mines." : "Both moves were safe.")
      : `${coord(mines.has(a) ? a : b)} was a mine. ${coord(mines.has(a) ? b : a)} was safe.`;
    result = `<strong>${winner}</strong> ${click} Dots show mines.`;
  }
  el("outcome").innerHTML = result;
}

function cellInfo(i) {
  const v = item.view[i];
  if (v === "F") return ["Flagged mine"];
  if (v !== "-") return [v === "0" ? "Open · no adjacent mines" : `Open · clue ${v}`];
  if (isExact) return [i === item.moves[0] ? "Exact search" : i === item.moves[1] ? "Hill 4:1" : "Covered"];
  const parts = [`Safety ${pct(safety[i])}`];
  if (ranks.has(i)) parts.push(`Score ${fixed(item.scores[i])}`, `Rank ${ranks.get(i)}`);
  else parts.push("Outside candidate set");
  if (revealed) parts.push(mines.has(i) ? "Mine" : "Safe");
  return parts;
}

function inspect(i) {
  el("inspect").innerHTML = `<b>${coord(i)}</b>` + cellInfo(i).map(t => `<span>${t}</span>`).join("");
  for (const axis of board.querySelectorAll(".axis.active")) axis.classList.remove("active");
  el("col"+i%30).classList.add("active");
  el("row"+Math.floor(i/30)).classList.add("active");
}

function selectCell(i, scroll = false) {
  pinned = i;
  board.querySelector(".selected")?.classList.remove("selected");
  const active = el("c"+i);
  active.classList.add("selected");
  board.setAttribute("aria-activedescendant", active.id);
  el("comparison").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.cell === i));
  inspect(i);
  if (scroll && viewport.classList.contains("zoomed")) {
    const box = active.getBoundingClientRect(), frame = viewport.getBoundingClientRect();
    if (box.left < frame.left || box.right > frame.left + viewport.clientWidth)
      viewport.scrollLeft += box.left - frame.left - viewport.clientWidth/2;
    if (box.top < frame.top || box.bottom > frame.top + viewport.clientHeight)
      viewport.scrollTop += box.top - frame.top - viewport.clientHeight/2;
  }
}

function setZoom(zoom) {
  viewport.classList.toggle("zoomed", zoom);
  const control = el("zoom-board");
  control.title = zoom ? "Fit board" : "Zoom in";
  control.setAttribute("aria-label",control.title);
  control.setAttribute("aria-pressed",zoom);
  control.innerHTML = icon(zoom ? "fit" : "zoom");
  if (zoom) selectCell(pinned,true);
}

function draw() {
  const mode = isExact ? "moves" : layer;
  const [a,b] = item.moves;
  const low = isExact ? 0 : item.scores[order.at(-1)];
  const high = isExact ? 1 : item.scores[a];
  function paint(t) {
    const from = mode === "scores" ? [226,234,255] : [254,205,159];
    const to = mode === "scores" ? [50,85,199] : [19,143,131];
    return "rgb("+from.map((value,i) => Math.round(value + t*(to[i]-value))).join(",")+")";
  }
  const legend = el("legend");
  if (mode === "moves") {
    legend.textContent = isExact ? `${fmt(item.layouts)} layouts` : `${order.length} candidates`;
  } else {
    const labels = mode === "scores" ? ["Lower score","Higher"] : ["0% safe","100%"];
    legend.innerHTML = `${labels[0]} <i class="ramp" style="background:linear-gradient(90deg,${paint(0)},${paint(1)})"></i> ${labels[1]}`;
  }
  let html = '<div aria-hidden="true"><span></span>';
  for (let x=0;x<30;x++) html += `<span class="axis" id="col${x}">${column(x)}</span>`;
  html += "</div>";
  for (let y=0;y<16;y++) {
    html += `<div role="row" aria-rowindex="${y+1}"><span aria-hidden="true" class="axis" id="row${y}">${y+1}</span>`;
    for (let x=0;x<30;x++) {
      const i=y*30+x, clue=item.view[i], hidden=clue==="-" || clue==="F";
      const mark = i === a || i === b;
      let classes = hidden ? "cell cover" : "cell", style = "";
      let text = hidden || clue==="0" ? "" : clue;
      if (hidden && mode === "safety") style = "--heat:"+paint(safety[i]);
      if (hidden && mode === "scores") style = "--heat:"+(ranks.has(i) ? paint((item.scores[i]-low)/(high-low || 1)) : "#d2d7df");
      if (mark) {
        classes += i === a ? " mark first" : " mark other";
        text = i === a ? (isExact ? "X" : "M") : "H";
      }
      if (clue==="F" || (revealed && mines.has(i))) classes+=" mine";
      else if (revealed && mark) classes+=" safe";
      const label = [coord(i), ...(mark ? [i === b ? "Hill" : isExact ? "Exact search" : "Mine Thinker"] : []), ...cellInfo(i)].join(", ");
      html += `<span role="gridcell" aria-colindex="${x+1}" aria-label="${label}" data-clue="${clue}" data-i="${i}" id="c${i}" class="${classes}" style="${style}">${text}</span>`;
    }
    html += "</div>";
  }
  board.innerHTML=html;
  board.setAttribute("aria-label", `Expert board. ${isExact ? "Exact search" : "Mine Thinker"} chooses ${coord(a)}. Hill chooses ${coord(b)}.`);
  selectCell(pinned);
}

// Scrolling a zoomed board under a stationary pointer must preserve keyboard focus.
board.addEventListener("pointermove", e => {
  if (e.pointerType === "mouse" && (e.movementX || e.movementY) && e.target.dataset.i !== undefined)
    inspect(+e.target.dataset.i);
});
board.addEventListener("pointerleave", () => inspect(pinned));
board.addEventListener("click", e => {
  if (e.target.dataset.i !== undefined) selectCell(+e.target.dataset.i);
});
board.addEventListener("keydown", e => {
  const x = pinned%30, start = pinned-x;
  const moves = {ArrowLeft: x ? pinned-1 : pinned, ArrowRight: x<29 ? pinned+1 : pinned,
    ArrowUp: pinned>=30 ? pinned-30 : pinned, ArrowDown: pinned<450 ? pinned+30 : pinned,
    Home: start, End: start+29};
  if (!Object.hasOwn(moves,e.key)) return;
  e.preventDefault();
  selectCell(moves[e.key],true);
});

function move(direction) {
  const set = isExact ? evidence.endgames : evidence.games;
  const ix = (set.indexOf(item) + direction + set.length) % set.length;
  setPosition(cases.indexOf(set[ix]));
}
el("prev").onclick = () => move(-1);
el("next").onclick = () => move(1);
for (const button of el("case-type").children) {
  button.onclick = () => {
    const index = lastCase[button.dataset.type];
    if (index !== current) setPosition(index);
  };
}
el("position").onchange = e => setPosition(+e.target.value);
el("zoom-board").onclick = () => setZoom(!viewport.classList.contains("zoomed"));
el("reveal").onclick = () => {
  revealed = !revealed;
  compare();
  draw();
};
el("layers").querySelectorAll("button").forEach(b => b.onclick = () => {
  layer = b.dataset.layer;
  for (const other of el("layers").children) other.setAttribute("aria-pressed",other===b);
  draw();
});

el("save-position").onclick = () => {
  const view = matrix(Array.from(item.view, v => v==="-" ? -1 : v==="F" ? -2 : Number(v)));
  const values = isExact
    ? {view, flagged:-2, moves:item.moves, layouts:item.layouts, wins:item.wins}
    : {model:evidence.model, game:item.index+1, view, safety:matrix(safety), scores:matrix(Array.from(item.view, (_,i)=>item.scores[i] ?? null)),
       mine_thinker:item.moves[0], hill:item.moves[1]};
  const prefix = isExact ? "" : `minethinker-${evidence.model.version}-`;
  save(prefix+fragment(item)+".json",JSON.stringify(values,null,2)+"\n","application/json");
};
el("share").hidden = !/^https?:$/.test(location.protocol);
el("share").onclick = async () => {
  const url = new URL(location.href);
  url.hash=fragment(item);
  try {
    await navigator.clipboard.writeText(url.href);
    el("notice").textContent="Link copied";
    setTimeout(()=>el("notice").textContent="",2000);
  } catch {
    window.prompt("Copy position link",url.href);
  }
};

const players = {
  N: ["Mine Thinker", "196-M keeps the safety model from Wider guesses and adds two networks that rank cells across the board. It plays without Hill."],
  H: ["Hill 4:1", "The reference solver. Its choices also supplied training examples."],
  R: ["Reward", "The original learned player, before training on Hill’s choices."],
  C: ["More outcomes", "Reward trained further using only game outcomes."],
  T: ["Near ties", "Reward also learned Hill’s choices among nearly equally safe moves."],
  W: ["Wider guesses", "Reward learned Hill’s choices across a wider range of guesses."],
  X: ["Hill + exact search", "A single search checks the endgame. Hill changes a guess only if it proves a better move."],
  Y: ["Hill + Mine Thinker", "If the first search hits its limits, a larger search checks moves in network order. It needs a proof to change Hill’s move."],
  Z: ["Hill + safety order", "If the first search hits its limits, a larger search checks the safest cells first. Its limits match the search guided by Mine Thinker."],
  Q: ["Hill + late guesses", "A separate model can override late guesses after 241 safe openings. Mine Thinker orders the endgame search."]
};
const playerName = k => players[k][0];
const comparisons = {
  live: ["NH","NR","NW","WR","WC","TR","TC","WT","HW","HR","HT"],
  search: ["YH","ZH","XH","YZ","QH","YX","ZX","QX","QY","QZ"]
};
let panel, study, digits;

function family(key) {
  if (panel==="search") return "10 search tests";
  if (key.startsWith("N")) return "3 whole-board tests";
  return ["WR","WC"].includes(key) ? "2 primary tests" : "6 secondary tests";
}
function pairData(key) {
  const first=study.rates[key[0]].wins, second=study.rates[key[1]].wins;
  const d=study.tests[key];
  return {...d, plus:first-d.both, minus:second-d.both, net:first-second, neither:study.n-first-second+d.both};
}
function showStudy(name, selected) {
  panel=name;
  study=evidence[panel];
  const live=panel==="live";
  digits=live ? 2 : 4;
  for (const b of el("panels").children) b.setAttribute("aria-pressed",b.dataset.panel===panel);
  el("study-text").textContent=live
    ? "24,000 live games per player. The learned players used no Hill solver during play."
    : "600,000 paired replays on a separate set of layouts. Each variant builds on Hill 4:1.";
  el("split").hidden=!live;
  const keys=comparisons[panel];
  const pick=el("contrast");
  pick.replaceChildren(...keys.map(k=>new Option(playerName(k[0])+" vs "+playerName(k[1]),k)));
  if (keys.includes(selected)) pick.value=selected;
  const link=el("example-link");
  const example=live ? evidence.games[0] : evidence.endgames[2];
  link.href="#"+fragment(example);
  link.textContent=(live ? "See Mine Thinker vs Hill" : "See exact search vs Hill")+" ↑";
  el("players").innerHTML=Object.keys(study.rates).map(k=>`<dt>${playerName(k)}</dt><dd>${players[k][1]}</dd>`).join("");
  showPair();
}
function chart(selected) {
  const live=panel==="live";
  const [low,high]=live ? [0.37,0.43] : [0.409,0.4138];
  const x=v=>pct((v-low)/(high-low),4);
  const rows=Object.entries(study.rates).sort((a,b)=>b[1].wins-a[1].wins);
  let html='<div role="row" class="rate head"><span role="columnheader">Player</span><span role="columnheader">Wins</span><span role="columnheader">Rate</span><span role="columnheader">95% interval</span></div>';
  for (const [k,d] of rows) {
    const rate=d.wins/study.n;
    const interval=`${pct(d.low,digits)} – ${pct(d.high,digits)}`;
    const accent=k===selected[0] ? "first" : k===selected[1] ? "other" : "";
    html+=`<div role="row" class="rate ${accent}">
      <span role="cell">${playerName(k)}</span><span role="cell">${fmt(d.wins)}</span><span role="cell"><strong>${pct(rate,digits)}</strong></span>
      <div role="cell" class="track" title="${interval}"><span class="sr">${interval}</span>
        <i class="whisker" style="left:${x(d.low)};width:${pct((d.high-d.low)/(high-low),4)}"></i><i class="point" style="left:${x(rate)}"></i>
      </div></div>`;
  }
  el("chart").innerHTML=`<div role="table" aria-label="Player results">${html}</div>
    <div class="rate" aria-hidden="true"><div class="scale">${[low,(low+high)/2,high].map(v=>`<span>${pct(v,live?0:2)}</span>`).join("")}</div></div>`;
}
function showPair() {
  const key=el("contrast").value, d=pairData(key);
  const a=playerName(key[0]), b=playerName(key[1]);
  const significant=d.adjusted<0.05;
  el("ordering-note").hidden=key!=="YH" && key!=="ZH";
  el("pair-explainer").innerHTML=Array.from(key,k=>
    `<p><strong>${playerName(k)}</strong> · ${players[k][1]}</p>`).join("");
  const pp=v=>signed(100*v,panel==="live" ? 3 : 4);
  const p=v=>v<0.0001 ? v.toExponential(2).replace(/e-(\d+)/," × 10<sup>−$1</sup>") : Number(v.toPrecision(3));
  chart(key);
  el("paired").innerHTML=`<div class="delta"><strong>${signed(d.net,0)}</strong> net wins for ${a}</div>
    <p>${pp(d.net/study.n)} percentage points<br>95% interval from ${pp(d.low)} to ${pp(d.high)}</p>
    <div class="bar" aria-hidden="true"><span style="width:${pct(d.plus/(d.plus+d.minus))}"></span></div>
    <div class="only"><span class="first"><b>${fmt(d.plus)}</b> ${a} only</span><span class="other"><b>${fmt(d.minus)}</b> ${b} only</span></div>
    <p>Both won ${fmt(d.both)} games. Both lost ${fmt(d.neither)}.</p>
    <p class="test">Exact p = ${p(d.p)} · Adjusted p = ${p(d.adjusted)}<br>
    ${significant ? "The evidence favors "+(d.net>0?a:b) : "The difference remains unresolved"} after adjusting for ${family(key)}.</p>`;
}
function rememberPair() {
  history.replaceState(null, "", "#compare-"+el("contrast").value);
}
for (const b of el("panels").children) b.onclick=()=>{
  if (b.dataset.panel===panel) return;
  showStudy(b.dataset.panel);
  rememberPair();
};
el("contrast").onchange=()=>{
  showPair();
  rememberPair();
};
el("save-results").onclick=()=>{
  const version = k => ["N","Y","Q"].includes(k) ? evidence.model.version : "";
  const rows=[["first","second","games","won_first","won_second","both","neither","first_only","second_only","net","rate_difference","low_95","high_95","exact_p","holm_p","family","first_mine_thinker_version","second_mine_thinker_version"]];
  for (const k of Object.keys(study.tests)) {
    const d=pairData(k);
    rows.push([playerName(k[0]),playerName(k[1]),study.n,study.rates[k[0]].wins,study.rates[k[1]].wins,d.both,d.neither,
      d.plus,d.minus,d.net,d.net/study.n,d.low,d.high,d.p,d.adjusted,family(k),version(k[0]),version(k[1])]);
  }
  save(`minethinker-${panel}.csv`,rows.map(row=>row.join(",")).join("\r\n")+"\r\n","text/csv");
};

function openSection(id, event) {
  const target=el(id);
  if (event) target.querySelector("h2").focus({preventScroll:true});
  else {
    // WebKit can restore the top of the page after a direct link has scrolled.
    const hash=location.hash;
    window.addEventListener("pageshow",()=>requestAnimationFrame(()=>{
      if (!scrollY && location.hash===hash) target.scrollIntoView();
    }),{once:true});
  }
  target.scrollIntoView();
}
function readLink(event) {
  const ix=cases.findIndex(row=>"#"+fragment(row)===location.hash);
  if (ix!==-1) {
    setPosition(ix,false);
    openSection("decisions",event);
    return;
  }
  if (!item) setPosition(0,false);
  const key=location.hash.match(/^#compare-([A-Z]{2})$/)?.[1];
  const studyName=Object.keys(comparisons).find(name=>comparisons[name].includes(key));
  if (studyName) {
    showStudy(studyName,key);
    openSection("results",event);
  }
}
function updateNav() {
  const linkList=document.querySelectorAll("nav a");
  const atEnd=window.innerHeight+scrollY >= document.documentElement.scrollHeight-2;
  const section=atEnd || el("method").getBoundingClientRect().top<100 ? "#method"
    : el("results").getBoundingClientRect().top<100 ? "#results"
    : el("decisions").getBoundingClientRect().top<100 ? "#decisions" : "#overview";
  linkList.forEach(a=>{
    if (a.hash===section) a.setAttribute("aria-current","location");
    else a.removeAttribute("aria-current");
  });
}
window.addEventListener("hashchange",readLink);
document.querySelectorAll(".highlights a, #example-link, #ordering-note a").forEach(a=>{
  a.addEventListener("click",event=>{ if (location.hash===a.hash) readLink(event); });
});
window.addEventListener("scroll",updateNav,{passive:true});
choices();
showStudy("live");
readLink();
updateNav();

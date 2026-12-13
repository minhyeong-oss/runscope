"use strict";
const $ = id => document.getElementById(id);
const videos = Object.keys(STUDY.videos);
const empty = () => Object.fromEntries(videos.map(v=>[v,{entries:[],done:false,pos:1}]));
let state = empty(), video = videos[0], rater = "", frame = 1, pending = {};
const sideName = {left:"왼발",right:"오른발"};
const columns = ["study_id","protocol_revision","rater_id","video","kind","side","frame","end_frame","time_ms","end_time_ms"];
const draft = readerDraft("test-video:"+STUDY.study_id);
const curr = () => state[video];
const info = () => STUDY.videos[video];
const say = (msg) => { $("notice").textContent = msg; };
const imageURL = n => "frames/"+video+"/"+String(n).padStart(5,"0")+".jpg";

function timeMs(name,n) {
  const info = STUDY.videos[name];
  const [num,den] = info.time_base.split("/").map(Number);
  return (info.ticks[n-1]-info.ticks[0])*num/den*1000;
}
function persist() {
  if (!rater) return;
  try {
    draft.write(rater,{state,video,pending});
    $("autosave").textContent="이 브라우저에 자동 저장됨";
  } catch {
    $("autosave").textContent="이 브라우저에서는 자동 저장을 사용할 수 없습니다. 작업 중 CSV로 백업하세요.";
  }
}
function resize() {
  const stage = $("stage");
  const image = $("frame");
  const ratio = info().width/info().height;
  const fit = Math.min(stage.clientWidth,stage.clientHeight*ratio);
  image.style.width = Math.floor(fit*Number($("zoom").value))+"px";
}
function show(next) {
  frame = Math.max(1,Math.min(info().ticks.length,Math.trunc(next)||1));
  curr().pos = frame;
  $("position").textContent = frame+" / "+info().ticks.length+" · "+(timeMs(video,frame)/1000).toFixed(3)+"초";
  for (const id of ["seek","jump"]) { $(id).max = info().ticks.length; $(id).value = frame; }
  $("frame").src = imageURL(frame);
  for (const n of [frame-1,frame+1]) if (n>0 && n<=info().ticks.length) { const pre=new Image(); pre.src=imageURL(n); }
  resize();
  persist();
}
function render() {
  document.querySelectorAll("[data-video]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.video===video)));
  $("completed").checked = curr().done;
  $("completed").disabled = !rater;
  $("open-ranges").textContent = Object.entries(pending).filter(([k])=>k.startsWith(video+":"))
    .map(([k,n])=>sideName[k.split(":")[1]]+" F"+n+"부터 열림").join(" · ");
  $("annotations").replaceChildren();
  const sorted = [...curr().entries].sort((a,b)=>a.frame-b.frame);
  for (const e of sorted) {
    const row = document.createElement("div");
    row.className = "row";
    const go = document.createElement("button");
    go.textContent = sideName[e.side]+" · "+(e.kind==="contact"?"접지 F"+e.frame:"판독 불가 F"+e.frame+"–F"+e.end_frame);
    go.onclick = () => show(e.frame);
    const remove = document.createElement("button");
    remove.textContent = "삭제";
    remove.disabled = !rater;
    remove.onclick = () => { curr().entries=curr().entries.filter(x=>x!==e); changed(); };
    row.append(go,remove);
    $("annotations").append(row);
  }
  const n = side => sorted.filter(e=>e.kind==="contact" && e.side===side).length;
  $("counts").textContent = "왼발 "+n("left")+"건 · 오른발 "+n("right")+"건";
  $("completions").textContent = videos.map(v=>v+" "+(state[v].done?"완료":"진행 중")).join(" · ");
  $("save").disabled = !rater || videos.some(v=>!state[v].done) || Object.keys(pending).length>0;
  $("backup").disabled = !rater;
  $("import").disabled = !rater;
}
function changed() {
  curr().done = false;
  persist();
  render();
}
function loadRater() {
  const id = $("rater").value.trim();
  if (!READER_ID.test(id)) { say("팀에서 지정한 rater01~rater04 중 하나를 입력하세요."); return; }
  if (id===rater) { say(id+" 판독을 사용 중입니다."); return; }
  persist();
  rater=id;
  draft.setCurrentReader(id);
  let saved;
  try { saved=draft.read(id); } catch {}
  state=saved?.state||empty();
  pending=saved?.pending||{};
  video=videos.includes(saved?.video)?saved.video:videos[0];
  $("csv").value="";
  show(curr().pos); render(); say(id+" 판독을 열었습니다.");
}
function mark(side) {
  if (!rater) { say("먼저 판독자 ID를 열어 주세요."); return; }
  if (curr().entries.some(e=>e.kind==="uncertain" && e.side===side && e.frame<=frame && frame<=e.end_frame)) { say("같은 발의 판독 불가 구간입니다."); return; }
  const previous = curr().entries.find(e=>e.kind==="contact" && e.side===side && e.frame===frame);
  if (previous) { say("이미 기록한 접지입니다. 수정은 목록에서 삭제해 주세요."); return; }
  curr().entries.push({kind:"contact",side,frame});
  changed(); say(sideName[side]+" F"+frame+" 접지 저장");
}
function range(side) {
  if (!rater) { say("먼저 판독자 ID를 열어 주세요."); return; }
  const k=video+":"+side;
  if (!(k in pending)) { pending[k]=frame; changed(); say("끝 프레임으로 이동한 뒤 같은 버튼을 누르세요."); return; }
  const [start,end]=[pending[k],frame].sort((a,b)=>a-b);
  if (curr().entries.some(e=>e.kind==="contact" && e.side===side && start<=e.frame && e.frame<=end)) {
    say("이 구간에 같은 발 접지가 있습니다. 접지를 삭제하거나 다른 끝 프레임을 고르세요.");
    return;
  }
  curr().entries.push({kind:"uncertain",side,frame:start,end_frame:end});
  delete pending[k];
  changed();
  say(sideName[side]+" 판독 불가 구간 저장");
}
function exportCsv(final) {
  if (!rater || (final && $("save").disabled)) return;
  const rows=[columns];
  for (const name of videos) {
    const item=state[name];
    for (const e of [...item.entries].sort((a,b)=>a.frame-b.frame)) {
      rows.push([STUDY.study_id,CONTACT_PROTOCOL,rater,name,e.kind,e.side,e.frame,e.end_frame||"",timeMs(name,e.frame).toFixed(6),e.end_frame?timeMs(name,e.end_frame).toFixed(6):""]);
    }
    if (!final) {
      for (const side of Object.keys(sideName)) {
        const start=pending[name+":"+side];
        if (start) rows.push([STUDY.study_id,CONTACT_PROTOCOL,rater,name,"uncertain_open",side,start,"",timeMs(name,start).toFixed(6),""]);
      }
    }
    if (item.done) rows.push([STUDY.study_id,CONTACT_PROTOCOL,rater,name,"complete","","","","",""]);
  }
  const content=rows.map(r=>r.join(",")).join("\n")+"\n";
  $("csv").value=content;
  downloadReaderCsv("runscope_IMG_0415_000_"+rater+(final?"":"_draft")+".csv",content);
  say("CSV를 내보냈습니다. 다운로드가 막히면 저장 영역의 텍스트를 복사할 수 있습니다.");
}
$("import").onchange = async e => {
  const file=e.target.files[0];
  const importingRater=rater;
  if (!rater || !file) { say("먼저 해당 CSV의 판독자 ID를 열어 주세요."); return; }
  try {
    const [head,...lines]=(await file.text()).trim().split(/\r?\n/);
    if (rater!==importingRater) return;
    if (head.replace(/^\ufeff/,"")!==columns.join(",")) throw Error("CSV 열 구성이 다릅니다.");
    const restored=empty(), openRanges={};
    for (const line of lines) {
      const [study,revision,id,v,kind,side,f,last]=line.split(",");
      if (study!==STUDY.study_id || revision!==CONTACT_PROTOCOL || id!==rater || !videos.includes(v)) throw Error("판독자 ID, 영상 묶음 또는 판독 기준이 다릅니다.");
      if (kind==="complete") { restored[v].done=true; continue; }
      const frame=Number(f), end=Number(last);
      if (!Object.hasOwn(sideName,side) || !["contact","uncertain","uncertain_open"].includes(kind) || !Number.isInteger(frame) || frame<1 || frame>STUDY.videos[v].ticks.length) throw Error("프레임 또는 발 정보가 올바르지 않습니다.");
      if (kind==="uncertain_open") { openRanges[v+":"+side]=frame; continue; }
      if (kind==="uncertain" && (!Number.isInteger(end) || end<frame || end>STUDY.videos[v].ticks.length)) throw Error("판독 불가 구간이 올바르지 않습니다.");
      restored[v].entries.push({kind,side,frame,end_frame:end||undefined});
    }
    if ((Object.values(state).some(x=>x.entries.length)||Object.keys(pending).length) && !confirm("현재 판독을 이 CSV 내용으로 바꿀까요?")) return;
    state=restored;pending=openRanges;show(curr().pos);render();say("CSV를 불러왔습니다.");
  } catch (err) { say(err.message); }
  finally { e.target.value=""; }
};
$("load").onclick = loadRater;
$("rater").addEventListener("keydown",e=>{ if (e.key==="Enter") loadRater(); });
$("seek").oninput=()=>show(Number($("seek").value));
$("jump").onchange=()=>show(Number($("jump").value));
$("zoom").onchange=resize;
window.addEventListener("resize",resize);
document.querySelectorAll("[data-step]").forEach(b=>b.onclick=()=>show(frame+Number(b.dataset.step)));
document.querySelectorAll("[data-video]").forEach(b=>b.onclick=()=>{video=b.dataset.video; show(curr().pos);render();});
document.querySelectorAll("[data-mark]").forEach(b=>b.onclick=()=>mark(b.dataset.mark));
document.querySelectorAll("[data-range]").forEach(b=>b.onclick=()=>range(b.dataset.range));
$("completed").onchange=()=>{
  if (Object.keys(pending).some(k=>k.startsWith(video+":"))) { say("열린 판독 불가 구간을 닫아 주세요."); render(); return; }
  curr().done=$("completed").checked;
  persist();render();
};
$("save").onclick=()=>exportCsv(true);
$("backup").onclick=()=>exportCsv(false);
document.addEventListener("keydown",e=>{
  if (e.altKey||e.ctrlKey||e.metaKey||["INPUT","TEXTAREA","SELECT","BUTTON","SUMMARY"].includes(e.target.tagName)) return;
  if (e.key==="ArrowLeft"||e.key==="ArrowRight") { e.preventDefault();show(frame+(e.key==="ArrowRight"?1:-1)*(e.shiftKey?10:1)); }
  if (e.key.toLowerCase()==="l") mark("left");
  if (e.key.toLowerCase()==="r") mark("right");
});
const lastReader=draft.currentReader();
if(READER_ID.test(lastReader)){ $("rater").value=lastReader;loadRater(); }
else { show(1);render(); }

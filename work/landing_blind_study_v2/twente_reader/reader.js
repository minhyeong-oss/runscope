"use strict";

const $ = id => document.getElementById(id);
const label = n => "F"+String(n).padStart(2,"0");
const draft = readerDraft("twente:"+DECK.id);
const fields = ["deck_id","protocol_revision","rater_id","clip","judgment"];
const windows = new Map(DECK.windows.map(w=>[w.id,w]));
let index=0, frame=1, answers={}, rater="";
function current(){return DECK.windows[index];}
for (const clip of DECK.windows) $("clip").add(new Option(clip.id,clip.id));

function persist(){
  if(!rater) return;
  try {
    draft.write(rater,{answers,index,frame});
    $("autosave").textContent="이 브라우저에 자동 저장됨";
  } catch {
    $("autosave").textContent="이 브라우저에서는 자동 저장을 사용할 수 없습니다. 작업 중 CSV로 백업하세요.";
  }
}
function loadRater(){
  const id=$("rater").value.trim();
  if(!READER_ID.test(id)){
    $("current-answer").textContent="팀에서 지정한 rater01~rater04 중 하나를 입력하세요.";
    return;
  }
  if(id===rater) return;
  const initial=!rater, openIndex=index, openFrame=frame;
  persist();
  rater=id;
  draft.setCurrentReader(id);
  let saved;
  try { saved=draft.read(id); }
  catch {}
  answers=saved?.answers||{};
  index=Number.isInteger(saved?.index)&&DECK.windows[saved.index]?saved.index:(initial?openIndex:0);
  show(saved?.frame||(initial?openFrame:1));
  render();
}
function resize(){
  const img=$("frame"), stage=$("stage");
  if(!img.naturalHeight) return;
  const width=Math.min(stage.clientWidth,stage.clientHeight*img.naturalWidth/img.naturalHeight);
  img.style.width=Math.floor(width*Number($("zoom").value))+"px";
}
function image(n){return "frames/"+current().id+"/"+String(n).padStart(2,"0")+".jpg";}
function show(n){
  const clip=current();
  frame=Math.max(1,Math.min(clip.count,n));
  $("clip").value=clip.id;
  $("seek").max=clip.count;
  $("seek").value=frame;
  $("position").textContent=clip.id+" · "+(clip.side==="left"?"왼발":"오른발")+" · "+label(frame)+" / "+label(clip.count);
  $("frame").src=image(frame);
  for(const j of [frame-1,frame+1]) if(j>0 && j<=clip.count){ const pre=new Image(); pre.src=image(j); }
  persist();
}
function render(){
  const filled=DECK.windows.filter(w=>Object.hasOwn(answers,w.id));
  $("progress").textContent=filled.length+" / "+DECK.windows.length+" 기록";
  $("result").value=filled.map(w=>w.id+"="+answers[w.id]).join(", ");
  $("download").disabled=!rater||filled.length!==DECK.windows.length;
  $("backup").disabled=!rater||!filled.length;
  $("import").disabled=!rater;
  $("copy").disabled=!rater||!filled.length;
  $("clear").disabled=!rater||!Object.hasOwn(answers,current().id);
  $("current-answer").textContent=answers[current().id] ? "기록됨 "+answers[current().id] : "미기록";
  $("notice").textContent=rater ? rater+" · "+current().id+" · "+(answers[current().id]||"미기록") : "판독자 ID를 입력하고 내 판독 열기를 누르세요.";
}
function save(unknown){
  const previous=rater, visible=current().id, selected=frame;
  if($("rater").value.trim()!==rater) loadRater();
  if(!rater){
    $("current-answer").textContent="판독자 ID를 입력한 뒤 다시 눌러 주세요.";
    $("rater").focus();
    return;
  }
  if($("rater").value.trim()!==rater) {
    $("current-answer").textContent="유효한 판독자 ID를 입력해 주세요.";
    return;
  }
  if((previous&&previous!==rater)||visible!==current().id||selected!==frame){
    $("current-answer").textContent="판독을 열었습니다. 프레임을 확인하고 다시 눌러 주세요.";
    return;
  }
  answers[current().id]=unknown?"?":label(frame);
  persist();
  render();
}
function clear(){
  if(!rater||$("rater").value.trim()!==rater) return;
  delete answers[current().id];
  persist();render();
}
function select(i){
  index=Math.min(DECK.windows.length-1,Math.max(0,i));
  show(1);render();
}
function exportCsv(final){
  if(final?$("download").disabled:$("backup").disabled) return;
  const rows=DECK.windows.filter(w=>Object.hasOwn(answers,w.id))
    .map(w=>[DECK.id,CONTACT_PROTOCOL,rater,w.id,answers[w.id]].join(","));
  downloadReaderCsv("runscope_twente_"+rater+"_"+DECK.id+(final?"":"_draft")+".csv",fields.join(",")+"\n"+rows.join("\n")+"\n");
}
$("import").onchange=async event=>{
  const file=event.target.files[0], importingRater=rater;
  if(!file||!importingRater) return;
  try {
    const [header,...rows]=(await file.text()).replace(/^\ufeff/,"").trim().split(/\r?\n/);
    if(rater!==importingRater) return;
    if(header!==fields.join(",")) throw Error("CSV 열 또는 판독 기준이 다릅니다.");
    const imported={};
    for(const row of rows){
      const [deck,revision,id,clip,answer,...extra]=row.split(",");
      const info=windows.get(clip);
      if(extra.length||deck!==DECK.id||revision!==CONTACT_PROTOCOL||id!==rater||!info||Object.hasOwn(imported,clip)){
        throw Error("세트, 판독자 ID 또는 판독 기준이 다릅니다.");
      }
      if(answer!=="?"&&(!/^F\d{2}$/.test(answer)||Number(answer.slice(1))<1||Number(answer.slice(1))>info.count)){
        throw Error("프레임 표기는 F01~F21 또는 ?여야 합니다.");
      }
      imported[clip]=answer;
    }
    if(Object.keys(answers).length&&!confirm("현재 판독을 이 CSV 내용으로 바꿀까요?")) return;
    answers=imported;persist();render();
    $("notice").textContent="CSV에서 "+Object.keys(imported).length+"세트를 불러왔습니다.";
  } catch(err) { $("notice").textContent=err.message; }
  finally { event.target.value=""; }
};
$("load").onclick=loadRater;
$("rater").addEventListener("keydown",e=>{if(e.key==="Enter")loadRater();});
$("clip").onchange=()=>select($("clip").selectedIndex);
$("seek").oninput=()=>show(Number($("seek").value));
$("prev").onclick=()=>show(frame-1);
$("next").onclick=()=>show(frame+1);
$("mark").onclick=()=>save(false);
$("unknown").onclick=()=>save(true);
$("clear").onclick=clear;
$("advance").onclick=()=>select(index+1);
$("zoom").onchange=resize;
$("frame").onload=resize;
window.addEventListener("resize",resize);
document.addEventListener("keydown",e=>{
 if(e.altKey||e.ctrlKey||e.metaKey||["BUTTON","INPUT","SELECT","TEXTAREA"].includes(e.target.tagName)) return;
 if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();show(frame+(e.key==="ArrowLeft"?-1:1));}
});
$("copy").onclick=async ()=>{
  $("result").select();
  try { await navigator.clipboard.writeText($("result").value); $("notice").textContent="응답을 복사했습니다."; }
  catch { $("notice").textContent="선택된 응답을 복사하세요."; }
};
$("download").onclick=()=>exportCsv(true);
$("backup").onclick=()=>exportCsv(false);
const lastReader=draft.currentReader();
if(READER_ID.test(lastReader)){ $("rater").value=lastReader;loadRater(); }
else { show(1);render(); }

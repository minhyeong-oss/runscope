'use strict'
const $ = id => document.getElementById(id)
const key = 'runscope-product-assisted-v1:'
const labels = {left:'왼발',right:'오른발',landing:'착지',toe_off:'이지',unreadable:'판독 불가'}
let selected=null, history=[]
let id='', records={}, index=0, pos=1, timer=null, loaded=false
const clip=()=>CLIPS[index]
const record=()=>records[clip().id] ||= {pos:clip().first,events:clip().events.map(e=>({...e})),done:false,pending:null}
const say=text=>{ $('message').textContent=text }
function save(){
  if(!id)return
  record().pos=pos
  try{localStorage.setItem(key+id,JSON.stringify({index,records}));localStorage.setItem(key+'@active',id)}
  catch{say('브라우저 저장 실패. 닫기 전에 CSV를 내려받아.')}
}
function pause(){clearInterval(timer);timer=null;$('play').textContent='느리게 재생'}
function show(n){
  pos=Math.min(clip().last,Math.max(clip().first,n));loaded=false
  const img=$('picture'),url='../four_event_reader/frames/'+clip().id+'/'+String(pos).padStart(5,'0')+'.jpg'
  img.onload=()=>{if(img.getAttribute('src')===url)loaded=true}
  img.onerror=()=>{loaded=false;say('프레임을 열 수 없어. frames 폴더 위치를 확인해.')}
  img.src=url
  if(img.complete && img.naturalWidth)loaded=true
  $('jump').min=clip().first;$('jump').max=clip().last;$('jump').value=pos
  $('slider').min=clip().first;$('slider').max=clip().last;$('slider').value=pos
  $('frame').textContent='F'+pos+' ('+clip().first+'–'+clip().last+')'+'　·　'+((clip().pts[pos-1]-clip().pts[0])*clip().num/clip().den).toFixed(4)+'초'
  $('here').textContent=record().events.filter(e=>!e.deleted && e.start===pos).map(e=>labels[e.side]+' '+labels[e.type]).join(' · ')
  save()
}
function controls(){
  const r=record()
  $('who').textContent=id?'판독 중 · '+id+'　|　완료 '+Object.values(records).filter(x=>x.done).length+' / '+CLIPS.length:'먼저 판독자 ID를 열어 줘.'
  document.querySelectorAll('[data-event],#range,#cancel').forEach(b=>b.disabled=!id||r.done)
  $('done').disabled=!id;$('csv').disabled=!id
  $('done').textContent=r.done?'완료 해제':'이 영상 판독 완료'
  $('range').textContent=r.pending?labels[r.pending.side]+' F'+r.pending.start+'부터 · 여기서 끝':'판독 불가 시작'
  $('side').disabled=!!r.pending
  const active=r.events.find(e=>e.uid===selected && !e.deleted)
  $('selected').textContent=active?'선택 · '+labels[active.side]+' '+labels[active.type]+' F'+active.start:'선택된 후보 없음'
  for(const k of ['move','remove'])$(k).disabled=!id||r.done||!active
  $('undo').disabled=!id||r.done||!history.length
  $('list').replaceChildren()
  for(const e of [...r.events].filter(e=>!e.deleted).sort((a,b)=>a.start-b.start)){
    const li=document.createElement('li'),jump=document.createElement('button')
    jump.textContent='F'+e.start+(e.end!==e.start?'–F'+e.end:'')
    if(e.uid===selected)li.className='selected'
    jump.onclick=()=>pick(e)
    li.append(jump,'　'+labels[e.side]+' '+labels[e.type]+'　'+(e.original?(e.original===e.start?'모델 후보':'이동됨 · 원래 F'+e.original):'직접 추가'));$('list').append(li)
  }
  $('here').textContent=r.events.filter(e=>!e.deleted && e.start===pos).map(e=>labels[e.side]+' '+labels[e.type]).join(' · ')
}
function remember(){history.push(JSON.stringify(record().events));if(history.length>100)history.shift()}
function pick(e){pause();selected=e.uid;show(e.start);controls()}
function advance(dir){
  const ordered=record().events.filter(e=>!e.deleted).sort((a,b)=>a.start-b.start)
  const i=ordered.findIndex(e=>e.uid===selected)
  const target=i<0?(dir>0?ordered.find(e=>e.start>=pos):ordered.slice().reverse().find(e=>e.start<=pos)):ordered[i+dir]
  if(target)pick(target);else say('이 방향에 후보가 더 없어.')
}
$('prev').onclick=()=>advance(-1);$('next').onclick=()=>advance(1)
$('move').onclick=()=>{pause();if(!loaded)return;const r=record(),e=r.events.find(e=>e.uid===selected)
  if(!e||r.done||e.type==='unreadable'){say('판독 불가 범위는 삭제 후 다시 지정해.');return}
  if(r.events.some(o=>o!==e&&!o.deleted&&o.type===e.type&&o.side===e.side&&o.start===pos)){say('같은 이벤트가 이미 있어.');return}
  remember();e.start=e.end=pos;say('선택한 후보를 F'+pos+'로 이동했어.');controls();save()}
$('remove').onclick=()=>{const r=record(),e=r.events.find(e=>e.uid===selected);if(!e||r.done)return;remember();e.deleted=true;selected=null;controls();save()}
$('undo').onclick=()=>{if(!history.length||record().done)return;record().events=JSON.parse(history.pop());selected=null;controls();save()}
function selectClip(i){pause();selected=null;history=[];index=i;$('clip').value=i;say('');show(record().pos);controls()}
function openRater(name){
  if(!/^[\p{L}\p{N}_-]{1,40}$/u.test(name)){say('ID는 한글·영문·숫자·밑줄·하이픈으로 입력해.');return}
  let stored
  try{stored=JSON.parse(localStorage.getItem(key+name)||'{}')}catch{say('저장된 기록을 읽을 수 없어.');return}
  pause();id=name;records=stored.records||{};$('rater').value=name;selectClip(stored.index||0)
}
function mark(side,type){
  pause()
  if(!id||record().done)return
  if(!loaded){say('프레임을 불러오는 중이야. 화면이 바뀐 뒤 다시 눌러 줘.');return}
  const r=record()
  if(r.events.some(e=>!e.deleted && e.start===pos && e.type===type && e.side===side)){say('이미 기록된 이벤트야.');return}
  remember();selected=crypto.randomUUID();r.events.push({uid:selected,side,type,start:pos,end:pos});say('F'+pos+'　'+labels[side]+' '+labels[type]+' 기록');controls();save()
}
function exportCsv(){
  const rows=[['rater_id','clip_id','clip_sha256','status','side','event','start_frame_1based','end_frame_1based','start_pts','end_pts','time_base_num','time_base_den','start_ms_from_first_frame','end_ms_from_first_frame','candidate_id','edit','model_frame','window_first','window_last','product_event_seconds']]
  for(const c of CLIPS){
    const r=records[c.id], status=r?.done?'complete':r?'draft':'unopened'
    const events=[...(r?.events||c.events)].sort((a,b)=>a.start-b.start)
    for(const e of [...events,null]){
      const a=e?c.pts[e.start-1]:null,b=e?c.pts[e.end-1]:null
      const ms=t=>t===null?'':((t-c.pts[0])*c.num/c.den*1000).toFixed(4)
      rows.push([id,c.id,c.sha,status,e?.side||'',e?.type||'clip_status',e?.deleted?'':e?.start||'',e?.deleted?'':e?.end||'',e?.deleted?'':a,e?.deleted?'':b,c.num,c.den,e?.deleted?'':ms(a),e?.deleted?'':ms(b),e?.uid||'',e?(e.deleted?'deleted':!e.original?'added':e.original===e.start?'unchanged':'moved'):'',e?.original||'',c.first,c.last,e?.continuous_s??''])
    }
  }
  const blob=new Blob(['\uFEFF'+rows.map(row=>row.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'})
  const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='runscope_product_assisted_'+id+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
CLIPS.forEach((c,i)=>$('clip').add(new Option((i+1)+' / '+CLIPS.length+'　'+c.id,i)))
$('clip').onchange=e=>selectClip(+e.target.value)
$('zoom').onchange=e=>{$('picture').style.height=100*Number(e.target.value)+'%'}
$('goto').onclick=()=>{const n=$('jump').valueAsNumber;if(Number.isInteger(n)&&n>=clip().first&&n<=clip().last){pause();show(n)}else say('영상 안의 프레임 번호를 입력해.')}
$('jump').onkeydown=e=>{if(e.key==='Enter')$('goto').click()}
$('slider').oninput=e=>{pause();show(+e.target.value)}
document.querySelectorAll('[data-step]').forEach(b=>b.onclick=()=>{pause();show(pos+Number(b.dataset.step))})
document.querySelectorAll('[data-event]').forEach(b=>b.onclick=()=>mark(...b.dataset.event.split(',')))
$('play').onclick=()=>{if(timer){pause();return}if(pos===clip().last)show(clip().first);$('play').textContent='일시정지';timer=setInterval(()=>{if(pos>=clip().last)pause();else if(loaded)show(pos+1)},80)}
$('start').onclick=()=>openRater($('rater').value.trim())
$('rater').onkeydown=e=>{if(e.key==='Enter')$('start').click()}
$('range').onclick=()=>{pause();if(!loaded)return;const r=record();if(!r.pending)r.pending={side:$('side').value,start:pos};else{if(pos<r.pending.start){say('끝 프레임이 시작보다 앞에 있어.');return}remember();r.events.push({uid:crypto.randomUUID(),...r.pending,type:'unreadable',end:pos});r.pending=null}controls();save()}
$('cancel').onclick=()=>{record().pending=null;controls();save()}
$('done').onclick=()=>{if(record().pending){say('판독 불가 구간의 끝을 기록하거나 시작을 취소해.');return}pause();record().done=!record().done;controls();save()}
$('csv').onclick=exportCsv
document.addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey||e.target.matches('input[type=text],input[type=number],select'))return
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();pause();show(pos+(e.key==='ArrowLeft'?-1:1)*(e.shiftKey?10:1))}
  else if(/^[1-4]$/.test(e.key)&&!e.repeat)document.querySelectorAll('[data-event]')[+e.key-1].click()
})
selectClip(0)
try{const last=localStorage.getItem(key+'@active');if(last)openRater(last)}catch{say('자동 저장을 사용할 수 없어. CSV로 보관해.')}

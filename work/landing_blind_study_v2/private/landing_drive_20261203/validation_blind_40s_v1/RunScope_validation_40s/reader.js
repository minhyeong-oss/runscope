'use strict'
const $ = id => document.getElementById(id)
const key = 'runscope-validation-40s-v1:'
const labels = {left:'왼발',right:'오른발',landing:'착지',toe_off:'이지',unreadable:'판독 불가'}
let id='', records={}, index=0, pos=1, timer=null, loaded=false
const clip=()=>CLIPS[index]
const record=()=>records[clip().id] ||= {pos:1,events:[],done:false,pending:null}
const say=text=>{ $('message').textContent=text }
function save(){
  if(!id)return
  record().pos=pos
  try{localStorage.setItem(key+id,JSON.stringify({index,records}));localStorage.setItem(key+'@active',id)}
  catch{say('브라우저 저장 실패. 닫기 전에 CSV를 내려받아.')}
}
function pause(){clearInterval(timer);timer=null;$('play').textContent='느리게 재생'}
function show(n){
  pos=Math.min(clip().pts.length,Math.max(1,n));loaded=false
  const img=$('picture'),url='frames/'+clip().id+'/'+String(pos).padStart(5,'0')+'.webp'
  img.onload=()=>{if(img.getAttribute('src')===url)loaded=true}
  img.onerror=()=>{loaded=false;say('프레임을 열 수 없어. frames 폴더 위치를 확인해.')}
  img.src=url
  if(img.complete && img.naturalWidth)loaded=true
  $('jump').max=clip().pts.length;$('jump').value=pos
  $('slider').max=clip().pts.length;$('slider').value=pos
  $('frame').textContent='F'+pos+' / '+clip().pts.length+'　·　'+((clip().pts[pos-1]-clip().pts[0])*clip().num/clip().den).toFixed(4)+'초'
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
  $('list').replaceChildren()
  for(const e of [...r.events].sort((a,b)=>a.start-b.start)){
    const li=document.createElement('li'),jump=document.createElement('button'),del=document.createElement('button')
    jump.textContent='F'+e.start+(e.end!==e.start?'–F'+e.end:'')
    jump.onclick=()=>{pause();show(e.start)}
    del.textContent='삭제';del.disabled=r.done;del.onclick=()=>{r.events=r.events.filter(x=>x!==e);controls();save()}
    li.append(jump,'　'+labels[e.side]+' '+labels[e.type]+'　',del);$('list').append(li)
  }
}
function selectClip(i){pause();index=i;$('clip').value=i;say('');show(record().pos);controls()}
function openRater(name){
  if(!/^rater0[1-4]$/.test(name)){say('배정받은 rater01, rater02, rater03, rater04 중 하나를 입력해.');return}
  let stored
  try{stored=JSON.parse(localStorage.getItem(key+name)||'{}')}catch{say('저장된 기록을 읽을 수 없어.');return}
  pause();id=name;records=stored.records||{};$('rater').value=name;selectClip(stored.index||0)
}
function mark(side,type){
  pause()
  if(!id||record().done)return
  if(!loaded){say('프레임을 불러오는 중이야. 화면이 바뀐 뒤 다시 눌러 줘.');return}
  const r=record()
  if(r.events.some(e=>e.start===pos && e.type===type && e.side===side)){say('이미 기록된 이벤트야.');return}
  r.events.push({side,type,start:pos,end:pos});say('F'+pos+'　'+labels[side]+' '+labels[type]+' 기록');controls();save()
}
function exportCsv(){
  const rows=[['rater_id','clip_id','clip_sha256','status','side','event','start_frame_1based','end_frame_1based','start_pts','end_pts','time_base_num','time_base_den','start_ms_from_first_frame','end_ms_from_first_frame']]
  for(const c of CLIPS){
    const r=records[c.id], status=r?.done?'complete':r?.events.length||r?.pending?'partial':'unmarked'
    const events=[...(r?.events||[])].sort((a,b)=>a.start-b.start)
    for(const e of [...events,null]){
      const a=e?c.pts[e.start-1]:null,b=e?c.pts[e.end-1]:null
      const ms=t=>t===null?'':((t-c.pts[0])*c.num/c.den*1000).toFixed(4)
      rows.push([id,c.id,c.sha,status,e?.side||'',e?.type||'clip_status',e?.start||'',e?.end||'',a,b,c.num,c.den,ms(a),ms(b)])
    }
  }
  const blob=new Blob(['\uFEFF'+rows.map(row=>row.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'})
  const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='runscope_validation_40s_'+id+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
CLIPS.forEach((c,i)=>$('clip').add(new Option((i+1)+' / '+CLIPS.length+'　'+c.id,i)))
$('clip').onchange=e=>selectClip(+e.target.value)
$('zoom').onchange=e=>{$('picture').style.height=100*Number(e.target.value)+'%'}
$('goto').onclick=()=>{const n=$('jump').valueAsNumber;if(Number.isInteger(n)&&n>=1&&n<=clip().pts.length){pause();show(n)}else say('영상 안의 프레임 번호를 입력해.')}
$('jump').onkeydown=e=>{if(e.key==='Enter')$('goto').click()}
$('slider').oninput=e=>{pause();show(+e.target.value)}
document.querySelectorAll('[data-step]').forEach(b=>b.onclick=()=>{pause();show(pos+Number(b.dataset.step))})
document.querySelectorAll('[data-event]').forEach(b=>b.onclick=()=>mark(...b.dataset.event.split(',')))
$('play').onclick=()=>{if(timer){pause();return}if(pos===clip().pts.length)show(1);$('play').textContent='일시정지';timer=setInterval(()=>{if(pos>=clip().pts.length)pause();else if(loaded)show(pos+1)},80)}
$('start').onclick=()=>openRater($('rater').value.trim())
$('rater').onkeydown=e=>{if(e.key==='Enter')$('start').click()}
$('range').onclick=()=>{pause();if(!loaded)return;const r=record();if(!r.pending)r.pending={side:$('side').value,start:pos};else{if(pos<r.pending.start){say('끝 프레임이 시작보다 앞에 있어.');return}r.events.push({...r.pending,type:'unreadable',end:pos});r.pending=null}controls();save()}
$('cancel').onclick=()=>{record().pending=null;controls();save()}
$('done').onclick=()=>{if(record().pending){say('판독 불가 구간의 끝을 기록하거나 시작을 취소해.');return}pause();record().done=!record().done;controls();save()}
$('csv').onclick=exportCsv
document.addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey||e.target.matches('input[type=text],input[type=number],select'))return
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();pause();show(pos+(e.key==='ArrowLeft'?-1:1)*(e.shiftKey?10:1))}
  else if(/^[1-4]$/.test(e.key)&&!e.repeat)document.querySelectorAll('[data-event]')[+e.key-1].click()
})
selectClip(0)
try{const last=localStorage.getItem(key+'@active');if(last)openRater(last)}catch{say('자동 저장을 사용할 수 없어. CSV로 보관해.')}

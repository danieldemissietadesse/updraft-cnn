import {advance, course, INTERVAL, launch, network, observe, RINGS, STEP_MS} from './flight.mjs';
import {paint} from './landscape.mjs';

const $ = id => document.getElementById(id);
const set = (id, value) => { $(id).textContent=value; };
const draw = paint($('sky'));
const pilot=network();
let phase='loading', solo=false, lift=false, courseNo=1;
let route, human, bot, prior, elapsed=0, lastFrame=0, checkpoint;
let humanTrail=[], botTrail=[], localSnapshot, worker, training=false, custom=false;
let lastPaint=0;
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const two = n=>String(n).padStart(2,'0');
const score = n=>String(n).padStart(3,'0');

function activationMap(id, values, rows, cols, count=1) {
  const c=$(id).getContext('2d'), max=Math.max(...values,0.00001);
  c.clearRect(0,0,c.canvas.width,c.canvas.height);
  const width=(c.canvas.width-8*(count-1))/count, height=c.canvas.height;
  const dx=width/cols, dy=height/rows;
  for(let k=0;k<count;k++) for(let row=0;row<rows;row++) for(let col=0;col<cols;col++){
    const value=values[k*rows*cols+row*cols+col]/max;
    c.fillStyle=value ? 'rgba(128,238,238,'+(.18+.82*value)+')':'#323d55';
    c.fillRect(Math.round(k*(width+8)+col*dx),Math.round(row*dy),Math.floor(dx)-1,Math.floor(dy)-1);
  }
}

function decision() {
  const obs=observe(bot,route);
  const action=pilot.act(obs,true);
  const [coast,up]=pilot.vizQ;
  const low=Math.min(coast,up,0), high=Math.max(coast,up,0);
  const span=high-low||1;
  for(let i=0;i<2;i++){
    $('q'+i).value=(pilot.vizQ[i]-low)/span;
    set('v'+i,pilot.vizQ[i].toFixed(2));
  }
  set('action',action?'Lift':'Coast');
  activationMap('grid',obs.slice(0,60),10,6);
  activationMap('filters',pilot.vizConv,8,4,6);
  return action;
}

function controls() {
  const active=phase==='flying'||phase==='paused';
  set('race',({flying:'Pause',paused:'Resume',ready:'Start race',finished:'Race again'})[phase]);
  set('watch',active?'End run':'Watch CNN');
  $('new').disabled=false;
  $('race').disabled=$('watch').disabled=$('trainOpen').disabled=false;
  $('yourScore').style.visibility=solo?'hidden':'visible';
  $('hint').hidden=phase!=='ready';
  $('notice').hidden=phase!=='finished'&&phase!=='paused';
  $('useLocal').disabled=active || !(localSnapshot?.trainSteps>0);
  $('restore').disabled=active;
  $('resetTraining').disabled=active&&custom;
}

function prepare() {
  phase='ready';solo=false;lift=false;elapsed=0;
  route=course(31001+courseNo);
  bot=launch();human=launch();prior={bot,human};
  humanTrail=[];botTrail=[];
  set('courseLabel','ALPINE CIRCUIT  /  '+two(courseNo));
  set('humanPoints','000');set('botPoints','000');set('rings','00 / '+RINGS);
  decision();
  controls();
}

function start(watch=false) {
  prepare();
  phase='flying';solo=watch;lastFrame=performance.now();
  $('sky').focus({preventScroll:true});
  set('status',watch?'Watching CNN pilot':'Race started. Tap to lift.');
  controls();
}
function pause() {
  if(phase==='flying'){
    phase='paused';
    set('result','Flight paused');
    set('summary','Press Resume or tap the sky to continue.');
  } else if(phase==='paused') {
    phase='flying';lastFrame=performance.now();
    $('sky').focus({preventScroll:true});
  }
  controls();
}
function tap() {
  if(phase==='loading')return;
  if(phase==='paused')return pause();
  if(phase==='ready'||phase==='finished')start();
  if(!solo) lift=true;
}

function tick() {
  prior={bot,human};
  const action=decision();
  bot=advance(bot,route,action);
  if(!solo)human=advance(human,route,lift);
  lift=false;
  if(!bot.crossing)return;
  set('humanPoints',score(human.points));set('botPoints',score(bot.points));
  set('rings',two(bot.tick/INTERVAL)+' / '+RINGS);
  if(!bot.done)return;
  phase='finished';
  const result=solo?'Pilot finished':human.points===bot.points?'Dead heat':human.points>bot.points?'You win':'CNN wins';
  const summary=(solo?'':'You '+human.hits+'/12 rings  ·  ')+'CNN '+bot.hits+'/12 rings';
  set('result',result);set('summary',summary);
  set('status',result+'. '+summary);
  controls();
}

function frame(now) {
  // Keep the idle preview inexpensive. A running flight always uses fixed-time physics.
  const interval=phase==='flying'?0:phase==='ready'&&!reducedMotion.matches?50:250;
  if(document.hidden || now-lastPaint<interval){requestAnimationFrame(frame);return;}
  lastPaint=now;
  if(phase==='flying'){
    elapsed+=Math.max(0,Math.min(250,now-lastFrame));
    while(elapsed>=STEP_MS && phase==='flying'){elapsed-=STEP_MS;tick();}
  }
  lastFrame=now;
  const ready=phase==='ready';
  const ambient=reducedMotion.matches?0:now;
  const f=phase==='finished'?1:elapsed/STEP_MS;
  const mix=(a,b)=>a+(b-a)*f;
  const planes=[];
  for(const [player,a,b,trail] of [[false,prior.bot,bot,botTrail],[true,prior.human,human,humanTrail]]) {
    if(player&&solo)continue;
    const y=ready?(.5+(player?-.095:.095)+.012*Math.sin(ambient/850+(player?0:1))):mix(a.y,b.y);
    if(ready||phase==='flying') {
      trail.push(y);
      if(trail.length>24)trail.shift();
    }
    planes.push({player,y,vy:mix(a.vy,b.vy),trail});
  }
  draw(route,mix(prior.bot.tick,bot.tick),planes,ambient,ready);
  requestAnimationFrame(frame);
}

$('race').onclick=()=>phase==='ready'||phase==='finished'?start():pause();
$('watch').onclick=()=>phase==='ready'||phase==='finished'?start(true):prepare();
$('new').onclick=()=>{courseNo=courseNo%100+1;prepare();};
$('sky').addEventListener('pointerdown',event=>{
  if(event.button===0){event.preventDefault();$('sky').focus({preventScroll:true});tap();}
});
document.addEventListener('keydown',e=>{
  if (e.key==='Escape'&&phase==='flying')pause();
  if(e.code!=='Space'||e.target.closest('button, a, input, select'))return;
  e.preventDefault();
  if (!e.repeat)tap();
});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&phase==='flying')pause();});
$('trainOpen').onclick=()=>{
  const open=$('trainer').hidden;
  $('trainer').hidden=!open;
  $('trainOpen').setAttribute('aria-expanded',String(open));
  set('trainOpen',open?'Hide training −':'Train your own +');
};

function displayTraining(data) {
  localSnapshot=data?.snapshot;
  training=Boolean(data?.running);
  const steps=localSnapshot?.envSteps??0;
  set('toggleTraining',training?'Pause training':steps?'Resume training':'Start training');
  $('toggleTraining').disabled=steps>=36000;
  if(steps>=36000)set('toggleTraining','Completed');
  $('progress').value=steps;
  set('trainingStats',steps.toLocaleString('en-US')+' of 36,000 steps'+
    (data?' · '+data.episode+' flights · loss '+data.loss.toFixed(3):''));
  set('trainingHint',steps>=320?'Latest training flight · '+data.lastHits+'/12 rings. Finish any active race before switching.':
    'Train for 320 steps to unlock the first update.');
  controls();
}

$('toggleTraining').onclick=()=>{
  if(!worker){
    worker=new Worker('./trainer.mjs',{type:'module'});
    worker.onmessage=e=>displayTraining(e.data);
    worker.onerror=()=>{
      worker?.terminate();worker=null;displayTraining();
      set('trainingHint','Training could not start. Serve the lab over HTTP and retry.');
    };
  }
  training=!training;
  set('toggleTraining',training?'Pause training':'Resume training');
  worker.postMessage(training?'train':'pause');
};

function switchPilot(snapshot,local) {
  if(!pilot.load(snapshot))throw Error('Invalid pilot weights');
  custom=local;
  set('pilotTag',(local?'Local':'Benchmark')+' · '+snapshot.envSteps.toLocaleString('en-US')+' steps');
  $('restore').hidden=!local;
  prepare();
}
$('resetTraining').onclick=()=>{
  worker?.terminate();worker=null;
  if(custom)switchPilot(checkpoint,false);
  displayTraining();
};
$('useLocal').onclick=()=>switchPilot(localSnapshot,true);
$('restore').onclick=()=>switchPilot(checkpoint,false);

try {
  const load=async file=>{
    const r=await fetch('./'+file);
    if(!r.ok)throw Error('Missing '+file);
    return r.json();
  };
  const [saved,report]=await Promise.all([load('pilot.json'),load('report.json')]);
  checkpoint=saved;
  switchPilot(checkpoint,false);
  set('resultText','The benchmark pilot averaged '+report.heldOut.rings.toFixed(2)+' of 12 rings, up from '+
    report.initial.rings.toFixed(2)+' before training. These are simulated flights using one training seed.');
  requestAnimationFrame(frame);
}catch(error){
  console.error(error);
  set('hint','Pilot unavailable. Serve the game over HTTP.');
  set('pilotTag','Offline');
}

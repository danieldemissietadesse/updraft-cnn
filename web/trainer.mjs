import {Trainer} from './flight.mjs';
const trainer = new Trainer();
let running = false;
function report() {
  const m = trainer.model;
  postMessage({snapshot:m.serialize(), running, episode:trainer.episode,
    loss:m.lastLoss, lastHits:trainer.last?.hits ?? null});
}
function update() {
  if (!running) return;
  for(let i=0;i<32 && trainer.model.envSteps<36000;i++) trainer.step();
  if (trainer.model.envSteps >= 36000) running = false;
  if (!running || trainer.model.envSteps % 160 === 0) report();
  if (running) setTimeout(update,0);
}
onmessage = e => {
  if(e.data === 'pause') { running=false;report(); }
  else if(!running) {running=true;update();}
};

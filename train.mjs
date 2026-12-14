import {writeFileSync, mkdirSync} from 'node:fs';
import {Trainer, evaluate, network} from './web/flight.mjs';

const directory = process.argv[2] || 'web';
mkdirSync(directory, {recursive:true});
const trainer = new Trainer();
const validation = [];
let best;
for (let steps = 0; steps <= 36000; steps++) {
  if (steps % 3000 === 0) {
    const {rings, points} = evaluate(trainer.model, 10000, 20);
    validation.push({steps, rings, points});
    console.log({steps, rings, points});
    if (!best || points > best.points) best = {points, checkpoint:trainer.model.serialize()};
  }
  if (steps < 36000) trainer.step();
}
const model = network();
const initial = evaluate(model, 20000, 64);
model.load(best.checkpoint);
const heldOut = evaluate(model, 20000, 64);
console.log({untrained:initial.rings, trained:heldOut.rings, points:heldOut.points});
writeFileSync(directory + '/pilot.json', JSON.stringify(best.checkpoint)+'\n');
writeFileSync(directory + '/report.json', JSON.stringify({
  bestStep: best.checkpoint.envSteps, validation, initial, heldOut
}, null, 2)+'\n');

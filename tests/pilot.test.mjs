import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {advance,course,launch,observe,network,Trainer,evaluate,INTERVAL,RADIUS,RINGS} from '../web/flight.mjs';
const json = name=>JSON.parse(readFileSync(new URL('../web/'+name+'.json',import.meta.url)));
const trained=json('pilot'), report=json('report');

test('the physics and score use the same crossing time and aperture',()=>{
  const s={...launch(),tick:INTERVAL-1,y:.535};
  const center=advance(s,[.5],true);
  assert.equal(center.points,100);
  assert.equal(center.hits,1);
  assert.equal(center.done,true);
  assert.throws(()=>advance(center,[.5],true));
  const miss=advance(s,[.5-RADIUS-.001],true);
  assert.equal(miss.points,0);
  assert.equal(miss.hits,0);
  assert.equal(observe(miss,[.5]),null);
  assert.equal(advance({...launch(),y:.05},[.5],true).boundary,true);
});

test('seeded courses respect the flight envelope and fixed episode length',()=>{
  for(let i=0;i<100;i++){
    const route=course(i);
    assert.deepEqual(route,course(i));
    assert.equal(route.length,RINGS);
    assert.ok(route.every((y,j)=>y>=.235&&y<=.765&&Math.abs(y-(route[j-1]??.5))<=.230001));
    let state=launch();
    while(!state.done)state=advance(state,route,state.tick%7===0);
    assert.equal(state.tick,RINGS*INTERVAL);
    assert.ok(state.points<=100*state.hits);
  }
});

test('observations expose only the visible map and four scalar inputs',()=>{
  const route=course(42),obs=observe(launch(),route);
  assert.equal(obs.length,64);
  assert.equal(obs[60],0);
  assert.equal(obs[61],0);
  assert.equal(obs[62],1);
  assert.deepEqual(obs,observe(launch(),[route[0],.5,.4]));
  assert.ok(obs.subarray(0,60).every((x,i)=>x===0||(x===1&&i%6===3)));
});

test('gradient updates learn in both layers and remain deterministic',()=>{
  const a=new Trainer(),b=new Trainer();
  const before=a.model.serialize();
  assert.equal(before.w.length,6430);
  for(let i=0;i<340;i++){a.step();b.step();}
  assert.equal(a.model.trainSteps,21);
  assert.notDeepEqual(a.model.serialize().w.slice(0,54),before.w.slice(0,54));
  assert.notDeepEqual(a.model.serialize().w.slice(-64),before.w.slice(-64));
  assert.deepEqual(a.model.serialize(),b.model.serialize());
  assert.notDeepEqual(a.model.cw,a.model.tcw);
  for(let i=0;i<179;i++)a.step();
  assert.deepEqual(a.model.cw,a.model.tcw);
  assert.equal(a.model.trainSteps,200);
});

test('checkpoint loading validates dimensions and finite weights before mutation',()=>{
  const p=network(), initial=p.serialize();
  assert.ok(!p.load({w:[]}));
  assert.ok(!p.load({...trained,w:trained.w.map((v,i)=>i===3?NaN:v)}));
  assert.deepEqual(p.serialize(),initial);
  assert.ok(p.load(trained));
  const obs=observe(launch(),course(31002));
  assert.equal(p.act(obs,true),Number(p.vizQ[1]>p.vizQ[0]));
  assert.equal(p.vizConv.length,192);
  assert.deepEqual(p.serialize(),trained);
});

test('all held-out flights reproduce from training and initial weights',()=>{
  const p=network();
  assert.deepEqual(evaluate(p,20000,64),report.initial);
  assert.ok(p.load(trained));
  assert.deepEqual(evaluate(p,20000,64),report.heldOut);
  const selected=report.validation.reduce((best,row)=>row.points>best.points?row:best);
  assert.equal(selected.steps,trained.envSteps);
  assert.equal(selected.steps,report.bestStep);
  assert.equal(evaluate(p,10000,20).points,selected.points);
  assert.equal(report.heldOut.scores.length,64);
});

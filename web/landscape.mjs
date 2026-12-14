// Original canvas scenery. Static layers are painted once per viewport size.
import {RADIUS, INTERVAL, randomStream} from './flight.mjs';

function polygon(c, points, fill) {
  c.beginPath();
  for (const [x,y] of points) c.lineTo(x,y);
  c.closePath();
  c.fillStyle = fill;
  c.fill();
}
function disk(c,x,y,r,fill) {
  c.fillStyle = fill;
  c.beginPath(); c.arc(x,y,r,0,2*Math.PI); c.fill();
}
function wash(c,h,colors) {
  const grad = c.createLinearGradient(0,0,0,h);
  for (const [p,color] of colors) grad.addColorStop(p,color);
  return grad;
}

function backdrop(c,w,h) {
  const rnd = randomStream(7461);
  const sx = w * 0.707, sy = h * 0.475, radius = Math.min(h * .137, w * .114);
  c.fillStyle = wash(c,h,[[0,'#242859'],[.29,'#985392'],[.5,'#ff9180'],[.65,'#ffd591'],[1,'#665584']]);
  c.fillRect(0,0,w,h);
  for(let i=0;i<120;i++) disk(c,rnd()*w,rnd()*h*.36,rnd()*.9,'#fff0cf99');
  const halo = c.createRadialGradient(sx,sy,radius*.7,sx,sy,radius*3.85);
  halo.addColorStop(0,'#fff69fba'); halo.addColorStop(.48,'#ffa76340'); halo.addColorStop(1,'#f9748300');
  c.fillStyle = halo; c.fillRect(0,0,w,h);
  disk(c,sx,sy,radius,'#fff4c4');
  // Lenticular clouds over the horizon.
  for(let i=0;i<55;i++) {
    const x = w*rnd(), y = h*(.23 + rnd()*.4);
    const span = (rnd()*.19+.03)*w;
    const high = h*(.002 + rnd()*.012);
    polygon(c,[[x-span*.5,y],[x-span*.18,y-high*.36],[x-span*.07,y-high],
      [x+span*.13,y-high*.62],[x+span*.5,y],[x,y+high*.18]],i%2?'#ffba9f35':'#ffd9ad46');
  }
  // A displaced midpoint ridge with contrasting facets and snow on the higher peaks.
  function ridge(points, base, light, snow, roughness) {
    const line=[];
    const jag = (a,b,depth,amp) => {
      if(depth===0) {line.push(a);return;}
      const m=[(a[0]+b[0])/2,(a[1]+b[1])/2+(rnd()-.5)*amp];
      jag(a,m,depth-1,amp*.62); jag(m,b,depth-1,amp*.62);
    };
    const anchors=points.map(([x,y])=>[x*w,y*h]);
    for(let i=1;i<anchors.length;i++) jag(anchors[i-1],anchors[i],5,roughness*h);
    line.push(anchors.at(-1));
    polygon(c,[...line,[w,h],[0,h]],base);
    for(let i=1;i<anchors.length-1;i++) {
      const [x,y] = anchors[i];
      if(y>=anchors[i-1][1]||y>=anchors[i+1][1]) continue;
      const sign = x<sx ? 1 : -1;
      const side = Array.from({length:24},(_,j)=>line[i*32+j*sign]);
      const foot = side.at(-1);
      polygon(c,[...side,[x+sign*w*.025,foot[1]+.04*h],[x+sign*w*.012,y+h*.06]],light);
      if(snow && y<h*.55) {
        const top = line.slice(i*32-10,i*32+10);
        polygon(c,[...top,[x+.007*w,y+h*.043],[x+.004*w,y+h*.026],
          [x-.012*w,y+h*.054],[x-.009*w,y+h*.03]],snow);
      }
    }
  }
  ridge([[0,.52],[.12,.61],[.21,.46],[.35,.64],[.5,.53],[.59,.63],[.67,.57],[.71,.62],
    [.8,.54],[.9,.61],[.98,.47],[1,.49]],'#b86885','#f3968e','#ffc3a3',.05);
  ridge([[0,.48],[.09,.4],[.18,.58],[.25,.52],[.37,.71],[.48,.62],[.59,.76],
    [.73,.68],[.825,.505],[.865,.549],[.92,.415],[1,.53]],'#704c81','#a46285','#efafa6',.05);
  ridge([[0,.59],[.14,.67],[.26,.61],[.435,.76],[.52,.8],[.63,.78],[.755,.72],
    [.85,.61],[.94,.65],[1,.57]],'#413d72','#594779',null,.03);
  // Alpine lake and its fragmented reflection.
  const water=h*.792;
  c.fillStyle = wash(c,h,[[0,'#ffc9ae'],[.792,'#e194a1'],[1,'#35406c']]);
  c.fillRect(0,water,w,h-water);
  for(let i=0;i<460;i++) {
    const d = rnd();
    const x = i%3 ? w*(.617+(rnd()-.5)*(.11+.3*d)) : rnd()*w;
    c.fillStyle = i%3 ? '#ffddba65':'#f9999f45';
    c.fillRect(x,water+h*d*.208,rnd()*.035*w,.4+rnd()*1.2);
  }
  // Foreground fir silhouettes frame the lake.
  function grove(side, reach, lift, color, factor){
    c.save();
    if(side<0) {c.translate(w,0);c.scale(-1,1);}
    const edge = [];
    for(let i=0;i<=180;i++){
      const u=i/180,x = reach*w*u;
      const y = h*(.958-lift*(1-u)**1.4 + .014*Math.sin(12*u));
      edge.push([x,y]);
      const size = h*(1-u)*(.018+rnd()**3*factor);
      const span = size*.16;
      for(let j=0;j<4;j++){
        const bottom = y-size*j*.17;
        const r=span*(1-j*.17);
        polygon(c,[[x-r,bottom],[x,bottom-size*.53],[x+r,bottom]],color);
      }
    }
    polygon(c,[...edge,[w*.7,h],[0,h]],color);
    c.restore();
  }
  grove(1,.525,.283,'#282e56',.14); grove(-1,.31,.27,'#282e56',.16);
  grove(1,.35,.15,'#131e39',.25); grove(-1,.24,.135,'#131e39',.23);
  c.fillStyle=wash(c,h,[[0,'#10162d55'],[.22,'#10162d00'],[.78,'#0b172900'],[1,'#0b172966']]);
  c.fillRect(0,0,w,h);
}

function gate(c,x,y,height,index,active,t) {
  const r = RADIUS * height;
  const rx = r*.33;
  c.save(); c.translate(x,y);
  c.beginPath(); c.ellipse(0,0,rx,r,0,0,2*Math.PI);
  c.fillStyle='#ffe09515'; c.fill();
  c.strokeStyle='#62255199'; c.lineWidth=7; c.stroke();
  c.shadowBlur=active?16:8; c.shadowColor='#ffe593';
  c.lineWidth=active?4:3; c.strokeStyle=active?'#fff6c1':'#ffda9d'; c.stroke();
  c.shadowBlur=0;
  c.setLineDash([2,8]);
  c.lineDashOffset=-t*.012;
  c.beginPath();c.ellipse(0,0,rx+6,r+7,0,0,2*Math.PI);
  c.strokeStyle='#fff9dcad';c.lineWidth=1.15;c.stroke(); c.setLineDash([]);
  for(const sign of [-1,1]){
    const a=sign*r;
    polygon(c,[[0,a-7],[7,a],[0,a+7],[-7,a]],'#fff6c2');
    disk(c,0,a,2,'#fb8562');
  }
  if(active){
    c.font='bold 10px ui-monospace,monospace';
    c.textAlign='center'; c.fillStyle='#181934b3';
    c.beginPath(); c.roundRect(-14,-r-30,28,16,5); c.fill();
    c.fillStyle='#fffae6'; c.fillText(String(index+1).padStart(2,'0'),0,-r-18);
  }
  c.restore();
}

function glider(c,x,y,vy,scale,player,trail,h) {
  const color=player?'#ff915a':'#67f2f4';
  c.save();
  if(trail.length>1) {
    const origin=x-trail.length*7*scale;
    const tail=c.createLinearGradient(origin,0,x,0);
    tail.addColorStop(0,color+'00');tail.addColorStop(1,color+'eb');
    c.lineWidth=3*scale;c.strokeStyle=tail;
    c.beginPath();
    trail.forEach((height,i)=>c.lineTo(origin+i*7*scale,height*h));
    c.lineTo(x,y);c.stroke();
  }
  c.translate(x,y); c.rotate(Math.atan(vy*8)); c.scale(scale,scale);
  c.shadowBlur=5; c.shadowColor='#240f39aa';
  polygon(c,[[-27,-15],[33,0],[-23,15],[-14,2]],'#23233e');
  c.shadowBlur=0;
  polygon(c,[[-24,-13],[29,0],[-9,0]],player?'#ffe6be':'#e9ffff');
  polygon(c,[[-9,0],[29,0],[-20,13]],color);
  polygon(c,[[-9,0],[-20,13],[-14,2],[23,0]],player?'#d64e37':'#2189ba');
  polygon(c,[[-24,-13],[-9,0],[-14,2]],player?'#ff8744':'#58e9fc');
  c.restore();
}

export function paint(canvas) {
  const ctx=canvas.getContext('2d'), landscape=document.createElement('canvas');
  let w=0,h=0;
  const resize=()=>{
    const dpr=Math.min(devicePixelRatio||1,2);
    w=canvas.clientWidth; h=canvas.clientHeight;
    if(!w||!h) return;
    canvas.width=landscape.width=Math.round(w*dpr);
    canvas.height=landscape.height=Math.round(h*dpr);
    const ground=landscape.getContext('2d');
    ground.scale(dpr,dpr);backdrop(ground,w,h);ctx.scale(dpr,dpr);
  };
  new ResizeObserver(resize).observe(canvas);
  resize();
  return (route,tick,humans,t,ready)=>{
    if(!w||!h) return;
    ctx.drawImage(landscape,0,0,w,h);
    const x=w*.212, spacing=w*(w<580?.43:.34);
    for(let i=0;i<route.length;i++){
      const cx=x+(i+1-tick/INTERVAL)*spacing;
      if(cx< -50||cx>w+50)continue;
      gate(ctx,cx,h*route[i],h,i,i===Math.floor(tick/INTERVAL),t);
    }
    const scale=Math.min(1.12,Math.max(.62,w/920));
    for(const a of humans){
      const y=a.y*h;
      glider(ctx,x,y,a.vy,scale,a.player,a.trail,h);
      if(ready){
        const label=a.player?'YOU':'CNN';
        ctx.font='bold 10px ui-monospace,monospace';
        ctx.textAlign='center';
        ctx.fillStyle='#11172fc9';
        ctx.beginPath();ctx.roundRect(x-20,y-40,40,18,6);ctx.fill();
        ctx.fillStyle=a.player?'#ffd3b0':'#93ffff';ctx.fillText(label,x,y-27);
      }
    }
  };
}

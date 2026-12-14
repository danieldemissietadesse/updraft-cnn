async page => {
  const assert=(pass,text)=>{if(!pass)throw Error(text);};
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  await page.reload({waitUntil:'domcontentloaded'});
  const get=id=>page.locator('#'+id);
  const click=async id=>get(id).click();
  const has=async (id,str)=>assert((await get(id).textContent()).includes(str),'Missing '+id+' '+str);
  await page.waitForSelector('#race:enabled');
  for(const width of [320,375,390,640,768,900,1024,1440]){
    await page.setViewportSize({width,height:920});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'overflow at '+width);
  }
  await click('race');
  await has('race','Pause');
  await page.keyboard.press('Space');
  await has('race','Pause');
  await page.keyboard.press('Escape');
  await has('race','Resume');
  await click('race');
  await click('watch');
  await has('race','Start race');
  await click('new');
  await has('courseLabel','02');
  await click('trainOpen');
  await click('toggleTraining');
  await page.waitForSelector('#useLocal:enabled',{timeout:15000});
  await click('toggleTraining');
  await has('toggleTraining','Resume training');
  await click('useLocal');
  await has('pilotTag','Local');
  await click('restore');
  await has('pilotTag','Benchmark');
  await click('resetTraining');
  assert(await get('useLocal').isDisabled(),'Local reset should clear weights');
  await page.setViewportSize({width:390,height:844});
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'mobile training overflow');
  await click('trainOpen');
  await click('watch');
  await page.waitForSelector('#notice:not([hidden])',{timeout:30000});
  await has('result','Pilot finished');
  await has('rings','12 / 12');
  await has('race','Race again');
  assert(!errors.length,errors.join('\n'));
  return await get('summary').innerText();
}

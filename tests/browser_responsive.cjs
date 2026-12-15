// Headed responsive/accessibility audit. Requires an already-running local app,
// Playwright, Chrome, FFmpeg/FFprobe and a local AXE_PATH (no external assets).
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {execFileSync}=require('node:child_process');
const url=process.env.B06_URL||'http://127.0.0.1:7860';
assert.ok(/^http:\/\/127\.0\.0\.1:\d+$/.test(url),'Use loopback audit server');
assert.ok(process.env.AXE_PATH,'Set AXE_PATH to local axe-core script');
const parent=path.resolve(__dirname,'../outputs/b18_ui_audit');
fs.mkdirSync(parent,{recursive:true});
const dir=fs.mkdtempSync(path.join(parent,'audit-'));
const report={dir,headless:false,states:[],jobs:[],keyboard:[],zoom:[],errors:[],external:[],failures:[],cacheRoots:[]};
const sizes=[[1920,1080],[1440,900],[1366,768],[768,1024],[390,844],[320,720]];
const ids=['vpp-header','workspace','settings','upload','intensity','audio','process','comparison','original','processed','status','stats','download','export-note'];
const fixtures={};
function save(){fs.writeFileSync(path.join(dir,'audit.json'),JSON.stringify(report,null,2))}
function check(condition,description){if(!condition)report.failures.push(description)}
function fixture(name,w,h,frames){
 const file=path.join(dir,name+'.mp4');
 execFileSync('ffmpeg',['-v','error','-n','-f','lavfi','-i','testsrc2=size='+w+'x'+h+':rate=12','-frames:v',String(frames),'-c:v','libx264','-pix_fmt','yuv420p','-an',file]);
 return file;
}
function attach(page){
 page.on('pageerror',e=>report.errors.push(e.message));
 page.on('request',r=>{
  if(/^https?:/.test(r.url())&&!r.url().startsWith(url+'/'))report.external.push(r.url());
  const m=r.url().match(/csx4208-video-[a-z0-9_]+/i)?.[0];
  if(m&&!report.cacheRoots.includes(m))report.cacheRoots.push(m);
 });
}
async function phase(page,values,timeout=60000){
 await page.waitForFunction(v=>v.includes(document.querySelector('#status .vpp-status')?.dataset.phase),values,{timeout});
}
async function ready(page){
 await page.locator('.gradio-container[data-vpp-ready=true]').waitFor();
 await page.evaluate(()=>document.fonts.ready);
 await page.locator('#process').waitFor();
}
async function theme(page,dark){
 if((await page.locator('.gradio-container').getAttribute('data-vpp-theme'))!==(dark?'dark':'light'))await page.locator('#theme-toggle').click();
}
async function choose(page,file){
 const upload=page.locator('#upload input[type=file]');
 if(!await upload.count()){
  await page.locator('#upload button').first().click();
  await upload.waitFor({state:'attached'});
  await phase(page,['idle']);
 }
 await upload.setInputFiles(file);
 await phase(page,['ready','error']);
 await page.waitForFunction(()=>!document.querySelector('.gradio-container')?.dataset.vppPending);
}
async function measure(page,label,scan=true,shot=true){
 const data=await page.evaluate(ids=>{
  const rect=e=>{const r=e.getBoundingClientRect();return [r.x+scrollX,r.y+scrollY,r.width,r.height].map(n=>Math.round(n*100)/100)};
  const els=Object.fromEntries(ids.map(id=>[id,document.getElementById(id)]).filter(x=>x[1]));
  const bounds=Object.fromEntries(Object.entries(els).map(([id,e])=>[id,rect(e)]));
  const root=document.querySelector('.gradio-container');
  const width=document.documentElement.clientWidth;
  const status=document.querySelector('#status .vpp-status');
  const videos=[...document.querySelectorAll('#original video,#processed video')].map(v=>({panel:v.closest('#original,#processed').id,rect:rect(v),width:v.videoWidth,height:v.videoHeight,ready:v.readyState,fit:getComputedStyle(v).objectFit}));
  return {phase:status?.dataset.phase,theme:root.dataset.vppTheme,inner:[innerWidth,innerHeight],clientWidth:width,doc:[document.documentElement.scrollWidth,document.documentElement.scrollHeight],dpr:devicePixelRatio,viewportScale:visualViewport.scale,screen:[screen.width,screen.height],rootPadding:getComputedStyle(root).paddingLeft,font:getComputedStyle(root.querySelector('h1')).fontFamily,bounds,videos,overflow:Object.entries(bounds).filter(([k,b])=>b[0]<-1||b[0]+b[2]>width+1).map(([k])=>k),reduced:matchMedia('(prefers-reduced-motion: reduce)').matches,barAnimation:status?.querySelector('.indeterminate')?getComputedStyle(status.querySelector('.indeterminate')).animationName:null};
 },ids);
 data.label=label;
 if(scan){
  if(!await page.evaluate(()=>!!window.axe))await page.addScriptTag({path:process.env.AXE_PATH});
  data.axe=await page.evaluate(async()=>{
   const r=await axe.run({runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}});
   return {version:axe.version,passes:r.passes.length,violations:r.violations.map(v=>({id:v.id,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))})),incomplete:r.incomplete.map(v=>({id:v.id,targets:v.nodes.map(n=>n.target)}))};
  });
  check(!data.axe.violations.length,label+': axe '+JSON.stringify(data.axe.violations));
 }
 check(data.doc[0]<=data.clientWidth+1&&!data.overflow.length,label+': horizontal overflow '+JSON.stringify(data.overflow));
 check(data.font.includes('Inter'),label+': font family');
 if(data.inner[0]<=768)check(data.rootPadding==='16px',label+': narrow gutter '+data.rootPadding);
 if(shot){await page.screenshot({path:path.join(dir,label+'.png'),fullPage:true,animations:'allow'});}
 report.states.push(data);save();return data;
}
async function tabs(page,label){
 // Chrome keeps its sequential focus start after blur; explicitly verify
 // the first control by reversing from the next, then traverse the page.
 await page.locator('#theme-toggle').focus();
 await page.keyboard.press('Tab');
 await page.keyboard.press('Shift+Tab');
 check(await page.evaluate(()=>document.activeElement?.id==='theme-toggle'),label+': reverse tab to theme');
 const items=[];
 for(let i=0;i<30;i++){
  if(i)await page.keyboard.press('Tab');
  const item=await page.evaluate(()=>{
   const e=document.activeElement,r=e.getBoundingClientRect(),s=getComputedStyle(e);
   return {tag:e.tagName,id:e.id,owner:e.closest('[id]')?.id||'',name:e.getAttribute('aria-label')||e.getAttribute('title')||e.labels?.[0]?.textContent.trim()||e.textContent.trim().slice(0,80),type:e.getAttribute('type'),rect:[r.x,r.y,r.width,r.height],outline:s.outlineStyle,outlineWidth:s.outlineWidth,focusVisible:e.matches(':focus-visible'),disabled:e.disabled||e.getAttribute('aria-disabled')==='true',media:!!e.closest('#original,#processed'),inViewport:r.bottom>0&&r.right>0&&r.top<innerHeight&&r.left<document.documentElement.clientWidth};
  });
  if(item.tag==='BODY'&&items.length)break;
  items.push(item);
 }
 const cdp=await page.context().newCDPSession(page);
 const ax=await cdp.send('Accessibility.getFullAXTree');
 const roles=['button','link','slider','spinbutton','checkbox','progressbar','video','group','status'];
 const nodes=ax.nodes.filter(n=>!n.ignored&&roles.includes(n.role?.value)).map(n=>({role:n.role.value,name:n.name?.value||'',focusable:n.properties?.find(p=>p.name==='focusable')?.value?.value||false}));
 report.keyboard.push({label,items,nodes});
 check(items.some(i=>i.id==='theme-toggle'),label+': theme not tabbable');
 check(items.some(i=>i.type==='checkbox'),label+': checkbox not tabbable');
 check(items.every(i=>!i.disabled),label+': disabled control tabbable');
 check(items.every(i=>i.inViewport),label+': focused control outside viewport');
 check(items.filter(i=>i.media).every(i=>i.rect[2]>=23&&i.rect[3]>=23),label+': media target below 24 CSS px');
 check(nodes.filter(n=>n.focusable&&['button','link','slider','spinbutton','checkbox'].includes(n.role)).every(n=>n.name),label+': unnamed focusable control');
 await cdp.detach();
}
async function keyboardPlayback(page,id){
 const panel=page.locator('#'+id);
 const video=panel.locator('video');
 const control=panel.locator('[data-vpp-play]');
 const seek=panel.locator('.vpp-seek');
 await video.evaluate(v=>{v.pause();v.currentTime=0;v.muted=true});
 await control.focus();
 await page.keyboard.press('Enter');
 await page.waitForFunction(id=>{const v=document.querySelector('#'+id+' video');return !v.paused&&v.currentTime>.15},id);
 await page.waitForFunction(id=>document.querySelector('#'+id+' [data-vpp-play]')?.getAttribute('aria-label')?.startsWith('Pause '),id,{timeout:5000});
 await page.keyboard.press('Space');
 await page.waitForFunction(id=>document.querySelector('#'+id+' video').paused,id);
 await page.waitForFunction(id=>document.querySelector('#'+id+' [data-vpp-play]')?.getAttribute('aria-label')?.startsWith('Play '),id,{timeout:5000});
 await page.keyboard.press('Tab');
 assert.equal(await seek.evaluate(e=>document.activeElement===e),true);
 await page.keyboard.press('Home');
 await page.waitForFunction(id=>document.querySelector('#'+id+' video').currentTime<.05,id);
 await page.keyboard.press('ArrowRight');
 await page.waitForFunction(id=>document.querySelector('#'+id+' video').currentTime>.05,id);
 await page.keyboard.press('End');
 await page.waitForFunction(id=>{const v=document.querySelector('#'+id+' video');return v.duration-v.currentTime<.15},id);
 const end=await video.evaluate(v=>v.currentTime);
 await page.keyboard.press('Home');
 await page.waitForFunction(id=>document.querySelector('#'+id+' video').currentTime<.05,id);
 const geometry=await panel.evaluate(e=>[...e.querySelectorAll('.controls .icon,.vpp-seek')].map(n=>({name:n.getAttribute('aria-label'),width:n.getBoundingClientRect().width,height:n.getBoundingClientRect().height})));
 check(geometry.every(g=>g.width>=23&&g.height>=23),id+': undersized playback control '+JSON.stringify(geometry));
 await page.screenshot({path:path.join(dir,'keyboard-'+id+'-320.png'),fullPage:false});
 report.keyboardPlayback??=[];
 report.keyboardPlayback.push({id,end,geometry});
}
async function play(page,id,w,h){
 const v=page.locator('#'+id+' video');
 await v.waitFor();
 await v.evaluate(e=>{e.muted=true;return e.play()});
 await page.waitForFunction(id=>{const v=document.querySelector('#'+id+' video');return v&&v.currentTime>.15&&v.readyState>=2&&!v.error},id);
 await v.evaluate(e=>{e.pause();e.currentTime=.5});
 await page.waitForFunction(id=>Math.abs(document.querySelector('#'+id+' video').currentTime-.5)<.1,id);
 const info=await v.evaluate(e=>({w:e.videoWidth,h:e.videoHeight,fit:getComputedStyle(e).objectFit}));
 assert.deepEqual(info,{w,h,fit:'contain'});
 return info;
}
async function matrix(browser){
 const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true});
 attach(page);
 await page.addInitScript(()=>{
  window.auditPerf={gaps:[],shifts:[],tasks:[],busy:[]};
  let last=0,lastBusy=false,lastPhase='';
  function tick(t){
   const s=document.querySelector('#status .vpp-status'),busy=s?.dataset.busy==='true';
   if(busy&&lastBusy)window.auditPerf.gaps.push(t-last);
   if(s&&s.dataset.phase!==lastPhase){lastPhase=s.dataset.phase;window.auditPerf.busy.push({t,phase:lastPhase});}
   last=t;lastBusy=busy;requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
  for(const [type,k] of [['layout-shift','shifts'],['longtask','tasks']])if(PerformanceObserver.supportedEntryTypes.includes(type))
   new PerformanceObserver(l=>{for(const e of l.getEntries())window.auditPerf[k].push({t:e.startTime,value:e.value??e.duration,recent:e.hadRecentInput??null})}).observe({type,buffered:true});
 });
 await page.goto(url);await ready(page);
 async function staticMatrix(state){
  for(const [w,h] of sizes){
   await page.setViewportSize({width:w,height:h});
   for(const dark of [false,true]){
    await theme(page,dark);
    await measure(page,state+'-'+w+'-'+(dark?'dark':'light'));
   }
  }
 }
 await staticMatrix('idle');
 await choose(page,fixtures.landscape);assert.equal(await page.locator('#process').isEnabled(),true);
 await staticMatrix('landscape-selected');
 await page.setViewportSize({width:1440,height:900});await theme(page,false);
 await tabs(page,'selected-desktop');
 await page.locator('#process').focus();await page.keyboard.press('Enter');
 await phase(page,['frames']);
 await measure(page,'landscape-busy-1440-light',true,true);
 await phase(page,['complete','error']);assert.equal(await page.locator('#status .vpp-status').getAttribute('data-phase'),'complete');
 await play(page,'original',640,360);await play(page,'processed',640,360);
 await staticMatrix('landscape-complete');
 await tabs(page,'complete-320-dark');
 await choose(page,fixtures.portrait);assert.equal(await page.locator('#process').isEnabled(),true);
 await staticMatrix('portrait-selected');
 // One real portrait job at every requested viewport, alternate theme and
 // reduce motion on narrow screens. The same fixture permits geometry comparison.
 for(const [w,h] of sizes){
  const dark=w<=768;
  await page.setViewportSize({width:w,height:h});await theme(page,dark);
  await page.emulateMedia({reducedMotion:dark?'reduce':'no-preference'});
  const tag='portrait-'+w+'-'+(dark?'dark':'light');
  const before=await measure(page,tag+'-before',false,false);
  const cdp=await page.context().newCDPSession(page);
  await cdp.send('Performance.enable');
  const a=await cdp.send('Performance.getMetrics');
  await page.locator('#process').focus();
  await page.keyboard.press('Enter');
  await phase(page,['frames']);
  const busy=await measure(page,tag+'-busy',true,true);
  check(busy.phase==='frames',tag+': missed busy sample');
  await phase(page,['complete','error']);
  assert.equal(await page.locator('#status .vpp-status').getAttribute('data-phase'),'complete');
  await page.waitForFunction(()=>document.activeElement?.id==='process',null,{timeout:5000});
  const after=await measure(page,tag+'-after',true,true);
  for(const id of ['settings','original','processed','status','stats','download']){
   const same=before.bounds[id].every((v,i)=>Math.abs(v-busy.bounds[id][i])<=1&&Math.abs(v-after.bounds[id][i])<=1);
   check(same,tag+': layout shift '+id+' '+JSON.stringify([before.bounds[id],busy.bounds[id],after.bounds[id]]));
  }
  const b=await cdp.send('Performance.getMetrics');await cdp.detach();
  const start=Object.fromEntries(a.metrics.map(m=>[m.name,m.value]));
  report.jobs.push({tag,phase:busy.phase,focus:await page.evaluate(()=>document.activeElement?.id),metrics:Object.fromEntries(b.metrics.filter(m=>['LayoutCount','RecalcStyleCount','LayoutDuration','ScriptDuration','TaskDuration'].includes(m.name)).map(m=>[m.name,m.value-start[m.name]]))});
  save();
 }
 await play(page,'original',360,640);await play(page,'processed',360,640);
 const [dl]=await Promise.all([page.waitForEvent('download'),page.locator('#download').click()]);
 const target=path.join(dir,'portrait-verified.mp4');await dl.saveAs(target);
 const stream=JSON.parse(execFileSync('ffprobe',['-v','error','-count_frames','-show_streams','-of','json',target],{encoding:'utf8'})).streams[0];
 assert.equal(stream.width,360);assert.equal(stream.height,640);assert.equal(stream.nb_read_frames,'72');
 report.portraitExport={width:stream.width,height:stream.height,frames:stream.nb_read_frames};
 await staticMatrix('portrait-complete');
 await page.setViewportSize({width:320,height:720});await tabs(page,'portrait-complete-320');
 await keyboardPlayback(page,'original');await keyboardPlayback(page,'processed');
 await choose(page,{name:'corrupt-with-a-very-long-unbroken-filename-for-narrow-screen-reflow.mp4',mimeType:'video/mp4',buffer:Buffer.from('invalid media')});
 await phase(page,['error']);assert.ok(await page.locator('#process').isDisabled());assert.ok(await page.locator('#download').isDisabled());
 await staticMatrix('error');
 report.performance=await page.evaluate(()=>window.auditPerf);save();
 await page.close();
}
async function nativeZoom(){
 const profile=path.join(dir,'zoom-profile');
 assert.ok(!fs.existsSync(profile));
 const context=await chromium.launchPersistentContext(profile,{channel:'chrome',headless:false,viewport:null,args:['--window-size=1440,1000','--window-position=20,20','--no-first-run','--disable-sync']});
 try{
  const settings=context.pages()[0]||await context.newPage();
  await settings.goto('chrome://settings/appearance');
  const select=settings.locator('select#zoomLevel');await select.waitFor();
  const page=await context.newPage();attach(page);await page.goto(url);await ready(page);
  for(const value of ['100%','125%','200%','100%']){
   await select.selectOption({label:value});await page.reload();await ready(page);
   await choose(page,fixtures.portrait);
   const cdp=await context.newCDPSession(page);
   const layout=await cdp.send('Page.getLayoutMetrics');
   const name='zoom-'+value.replace('%','')+'-'+report.zoom.length;
   const entry=await measure(page,name,true,false);
   const shot=await cdp.send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
   fs.writeFileSync(path.join(dir,name+'.png'),Buffer.from(shot.data,'base64'));
   report.zoom.push({value,devicePixelRatio:entry.dpr,cssViewport:entry.inner,layoutZoom:layout.cssVisualViewport.zoom,doc:entry.doc});save();
   await cdp.detach();
  }
  const base=report.zoom[0].devicePixelRatio;
  check(Math.abs(base-1.25)<.02,'Native 125% DPI not confirmed');
  check(Math.abs(report.zoom[1].devicePixelRatio/base-1.25)<.02,'125% browser zoom not confirmed');
  check(Math.abs(report.zoom[2].devicePixelRatio/base-2)<.02,'200% browser zoom not confirmed');
  check(Math.abs(report.zoom[3].devicePixelRatio-base)<.02,'Browser zoom not restored');
 }finally{await context.close()}
}
(async()=>{
 let browser;
 try{
  fixtures.landscape=fixture('landscape',640,360,72);
  fixtures.portrait=fixture('portrait',360,640,72);
  browser=await chromium.launch({channel:'chrome',headless:false});
  await matrix(browser);await browser.close();browser=null;
  await nativeZoom();
  check(!report.errors.length,'Page errors');check(!report.external.length,'External application requests');
  report.complete=true;
 }catch(e){report.fatal=String(e.stack||e);process.exitCode=1}
 finally{if(browser)await browser.close();save();console.log(JSON.stringify({dir,states:report.states.length,jobs:report.jobs.length,zoom:report.zoom,failures:report.failures,fatal:report.fatal,errors:report.errors,external:report.external}));if(report.failures.length)process.exitCode=1}
})();

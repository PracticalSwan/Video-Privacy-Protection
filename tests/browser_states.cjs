// Actual headed Chrome state/progress audit. Start app.py first.
// Optional AXE_PATH points to a local axe-core bundle. No network fixtures.
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const root = path.resolve(__dirname, '..');
const url = process.env.B06_URL || 'http://127.0.0.1:7860';
const parent = path.join(root, 'outputs', 'b17_ui_states');
fs.mkdirSync(parent, {recursive:true});
const evidence = fs.mkdtempSync(path.join(parent, 'audit-'));
const source = path.join(evidence, 'progress.avi');
const multiAudio = path.join(evidence, 'two-audio.mp4');
const ffmpeg = args => execFileSync('ffmpeg', ['-v','error','-n',...args]);
const report = {evidence, samples:[], errors:[], external:[], axe:[], metrics:{}};
const keys = ['settings','original','processed','status','stats','download'];
function makeFixtures() {
  ffmpeg(['-f','lavfi','-i','testsrc2=size=640x360:rate=24:duration=5',
          '-c:v','mpeg4','-an',source]);
  ffmpeg(['-f','lavfi','-i','testsrc=size=161x121:rate=12:duration=1',
          '-f','lavfi','-i','sine=frequency=440:duration=1',
          '-f','lavfi','-i','sine=frequency=660:duration=1',
          '-map','0:v:0','-map','1:a:0','-map','2:a:0','-c:v','libx264',
          '-pix_fmt','yuv444p','-c:a','aac','-shortest',multiAudio]);
}
async function run() {
  makeFixtures();
  const browser = await chromium.launch({channel:'chrome',headless:process.env.HEADED !== '1'});
  let page;
  try {
    page = await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true});
    const joins = [];
    page.on('pageerror',e=>report.errors.push(e.message));
    page.on('request',r=>{
      if(/^https?:/.test(r.url())&&!r.url().startsWith(url+'/'))report.external.push(r.url());
      if(r.method()==='POST'&&r.url().includes('/queue/join'))joins.push(r.postDataJSON()?.fn_index);
      const cache=decodeURIComponent(r.url()).match(/csx4208-video-[a-z0-9_]+/i)?.[0];
      if(cache&&!report.cacheRoots?.includes(cache))(report.cacheRoots??=[]).push(cache);
    });
    await page.addInitScript(({keys})=>{
      const log = window.vppAudit = {samples:[],gaps:[],shifts:[],longTasks:[],announcements:[],maxNative:0,maxBars:0};
      const visible = el => {
        const r=el.getBoundingClientRect(), s=getComputedStyle(el);
        return r.width>0&&r.height>0&&s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity)>0;
      };
      let previous, lastAnnouncement, lastFrame, lastBusy=false, scheduled=false;
      function sample() {
        scheduled=false;
        const status=document.querySelector('#status .vpp-status');
        if(!status)return;
        const bar=status.querySelector('[role=progressbar]');
        const phase=status.dataset.phase;
        const busy=status.dataset.busy==='true';
        const native=[...document.querySelectorAll('[data-testid=status-tracker]')].filter(visible).length;
        const bars=[...document.querySelectorAll('#status [role=progressbar]')].filter(visible).length;
        if(busy){log.maxNative=Math.max(log.maxNative,native);log.maxBars=Math.max(log.maxBars,bars);}
        const value=bar?.getAttribute('aria-valuenow'), total=bar?.getAttribute('aria-valuemax');
        const signature=[phase,value,total,native,bars,status.querySelector('p')?.textContent].join('|');
        const announcement=document.querySelector('.vpp-live')?.textContent;
        if(announcement&&announcement!==lastAnnouncement){log.announcements.push({t:performance.now(),text:announcement});lastAnnouncement=announcement;}
        if(signature===previous)return;
        previous=signature;
        const rects={};
        for(const id of keys){const r=document.getElementById(id)?.getBoundingClientRect();if(r)rects[id]=[r.x,r.y,r.width,r.height].map(v=>Math.round(v*100)/100);}
        const animation=status.querySelector('.indeterminate');
        const original=document.querySelector('#original video');
        log.samples.push({t:performance.now(),phase,busy,value,total,native,bars,rects,
          scrollY:window.scrollY,focus:document.activeElement?.id||document.activeElement?.tagName,
          sourcePresent:!!original,sourceSame:window.vppOriginal?original===window.vppOriginal:null,
          animation:animation?getComputedStyle(animation).animationName:null,
          reduced:matchMedia('(prefers-reduced-motion: reduce)').matches,
          visibility:document.visibilityState});
      }
      new MutationObserver(()=>{if(!scheduled){scheduled=true;queueMicrotask(sample)}})
        .observe(document,{subtree:true,childList:true,characterData:true,attributes:true,attributeFilter:['data-phase','data-busy','aria-valuenow','aria-valuemax','class','style']});
      for(const [type,target] of [['layout-shift','shifts'],['longtask','longTasks']]){
        if(PerformanceObserver.supportedEntryTypes.includes(type)){
          new PerformanceObserver(list=>{for(const e of list.getEntries())log[target].push({t:e.startTime,value:e.value??e.duration,recent:e.hadRecentInput??null})}).observe({type,buffered:true});
        }
      }
      function frame(t){const busy=document.querySelector('#status .vpp-status')?.dataset.busy==='true';
        if(busy&&lastBusy&&lastFrame!==undefined)log.gaps.push(t-lastFrame);
        lastFrame=t;lastBusy=busy;requestAnimationFrame(frame);}
      requestAnimationFrame(frame);
    },{keys});
    await page.goto(url);
    const button=page.locator('#process'), download=page.locator('#download');
    const phase=()=>page.locator('#status .vpp-status').getAttribute('data-phase');
    async function waitPhase(names, timeout=30000) {
      await page.waitForFunction(names=>names.includes(document.querySelector('#status .vpp-status')?.dataset.phase),names,{timeout});
    }
    async function choose(file) {
      const upload=page.locator('#upload input[type=file]');
      if(!(await upload.count())){
        await page.locator('#upload button').first().click();
        await upload.waitFor({state:'attached'});
        await waitPhase(['idle']);
      }
      await upload.setInputFiles(file);
      await waitPhase(['ready','error']);
      await page.waitForFunction(()=>!document.querySelector('.gradio-container')?.dataset.vppPending);
      assert.equal(await phase(),'ready');
      assert.equal(await button.isEnabled(),true);
      await page.locator('#original video').waitFor();
      await page.evaluate(()=>{window.vppOriginal=document.querySelector('#original video')});
      assert.equal(await download.isDisabled(),true);
    }
    async function axe(label){
      if(!process.env.AXE_PATH)return;
      if(!await page.evaluate(()=>!!window.axe))await page.addScriptTag({path:process.env.AXE_PATH});
      const before=await phase();
      const result=await page.evaluate(async()=>{const r=await axe.run();return{passes:r.passes.length,incomplete:r.incomplete.length,violations:r.violations.map(v=>({id:v.id,impact:v.impact,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))}))}});
      report.axe.push({label,before,after:await phase(),...result});
    }
    await button.waitFor();
    assert.equal(await button.isDisabled(),true);
    await axe('idle');
    await page.screenshot({path:path.join(evidence,'idle.png'),fullPage:true});
    await choose(source);
    await page.screenshot({path:path.join(evidence,'selected.png'),fullPage:true});
    const cdp=await page.context().newCDPSession(page);
    await cdp.send('Performance.enable');
    report.metrics.before=(await cdp.send('Performance.getMetrics')).metrics;
    const startJoin=joins.length;
    const initialAudio=await page.locator('#audio input').isChecked();
    await button.focus();
    // Two immediate submissions and a conflicting settings click.
    await page.evaluate(()=>{const b=document.querySelector('#process');b.click();b.click();document.querySelector('#audio input').click();document.querySelector('#upload button')?.click()});
    assert.equal(await page.locator('#audio input').isChecked(),initialAudio);
    await waitPhase(['models','preflight','frames','verify']);
    await page.screenshot({path:path.join(evidence,'busy.png'),fullPage:true});
    await waitPhase(['frames'],60000);
    assert.equal(await button.isDisabled(),true);
    assert.equal(await download.isDisabled(),true);
    assert.equal(await page.locator('#audio input').isDisabled(),true);
    const ax=await cdp.send('Accessibility.getFullAXTree');
    report.axProgress=ax.nodes.filter(n=>n.role?.value==='progressbar').map(n=>({name:n.name?.value,value:n.value?.value,properties:n.properties}));
    await page.screenshot({path:path.join(evidence,'frames.png'),fullPage:true});
    await axe('processing');
    await waitPhase(['complete','error'],180000);
    assert.equal(await phase(),'complete');
    await page.waitForFunction(()=>!document.querySelector('.gradio-container')?.dataset.vppPending);
    assert.equal(joins.length-startJoin,1,'Duplicate process event or conflicting settings request');
    assert.equal(await page.evaluate(()=>document.querySelector('#original video')===window.vppOriginal),true);
    assert.equal(await download.isEnabled(),true);
    report.metrics.after=(await cdp.send('Performance.getMetrics')).metrics;
    await page.waitForFunction(()=>document.activeElement?.id==='process',null,{timeout:5000});
    report.focusAfter=await page.evaluate(()=>document.activeElement?.id||document.activeElement?.tagName);
    const [dl]=await Promise.all([page.waitForEvent('download'),download.click()]);
    const saved=path.join(evidence,'verified.mp4');
    await dl.saveAs(saved);
    const streams=JSON.parse(execFileSync('ffprobe',['-v','error','-count_frames','-show_streams','-of','json',saved],{encoding:'utf8'})).streams;
    assert.equal(streams.length,1);assert.equal(streams[0].nb_read_frames,'120');
    assert.equal(streams[0].width,640);assert.equal(streams[0].height,360);
    await axe('complete');
    await page.screenshot({path:path.join(evidence,'complete.png'),fullPage:true});
    // Actual backend failure with an otherwise valid two-track audio source.
    await choose(multiAudio);
    await page.locator('#audio input').check();
    await page.waitForFunction(()=>document.querySelector('#status')?.innerText.includes('Settings changed'));
    await button.click();
    await waitPhase(['complete','error'],60000);
    assert.equal(await phase(),'error');
    assert.match(await page.locator('#status').innerText(),/audio/i);
    await page.waitForFunction(()=>document.activeElement?.id==='process',null,{timeout:5000});
    assert.equal(await download.isDisabled(),true);
    assert.equal(await button.isEnabled(),true);
    assert.equal(await page.evaluate(()=>document.querySelector('#original video')===window.vppOriginal),true);
    await axe('error');
    await page.screenshot({path:path.join(evidence,'error.png'),fullPage:true});
    await page.emulateMedia({reducedMotion:'reduce'});
    await page.locator('#theme-toggle').click();
    await page.setViewportSize({width:390,height:844});
    await page.waitForFunction(()=>document.querySelector('.gradio-container')?.dataset.vppTheme==='dark');
    await page.locator('#audio input').uncheck();
    await page.waitForFunction(()=>document.querySelector('#status')?.innerText.includes('Settings changed'));
    await button.click();
    await waitPhase(['complete','error'],60000);
    assert.equal(await phase(),'complete');
    assert.equal(await download.isEnabled(),true);
    await page.waitForFunction(()=>document.activeElement?.id==='process',null,{timeout:5000});
    await page.waitForFunction(()=>{const v=document.querySelector('#processed video');return v?.videoWidth===162&&v?.videoHeight===122});
    const [oddDownload]=await Promise.all([page.waitForEvent('download'),download.click()]);
    const oddSaved=path.join(evidence,'verified-odd.mp4');
    await oddDownload.saveAs(oddSaved);
    const [odd]=JSON.parse(execFileSync('ffprobe',['-v','error','-count_frames','-show_streams','-of','json',oddSaved],{encoding:'utf8'})).streams;
    assert.equal(odd.width,161);assert.equal(odd.height,121);assert.equal(odd.nb_read_frames,'12');
    await page.locator('#intensity input[type=number]').fill('2');
    await page.locator('#intensity input[type=number]').press('Tab');
    await page.waitForFunction(()=>document.querySelector('#status')?.innerText.includes('Settings changed'));
    assert.equal(await download.isDisabled(),true);
    assert.equal(await page.evaluate(()=>document.querySelector('#original video')===window.vppOriginal),true);
    await axe('mobile dark');
    await page.screenshot({path:path.join(evidence,'mobile.png'),fullPage:true});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2));
    const audit=await page.evaluate(()=>window.vppAudit);
    Object.assign(report,audit);
    const firstStart=audit.samples.findIndex(s=>s.phase==='models'||s.phase==='preflight');
    const firstEnd=audit.samples.findIndex((s,i)=>i>firstStart&&s.phase==='complete');
    const firstRun=audit.samples.slice(firstStart,firstEnd+1);
    assert.ok(firstRun.length>3&&firstRun.every(s=>s.sourceSame===true),'Source preview replaced during processing');
    assert.ok(firstRun.every(s=>JSON.stringify(s.rects)===JSON.stringify(firstRun[0].rects)),'Desktop processing layout shifted');
    assert.ok(firstRun.every(s=>s.scrollY===firstRun[0].scrollY),'Desktop processing scroll changed');
    assert.equal(audit.maxNative,0,'Native tracker visible during inline progress');
    assert.equal(audit.maxBars,1,'Expected one visible inline progress bar');
    assert.ok(audit.samples.some(s=>s.phase==='frames'&&Number(s.value)>0&&Number(s.total)===120),'No real frame progress');
    assert.ok(audit.samples.some(s=>s.phase==='verify'&&s.value===null),'No indeterminate verification');
    assert.ok(audit.samples.some(s=>s.phase==='source_preview'),'No source preview phase observed');
    assert.ok(audit.samples.some(s=>s.reduced&&s.animation==='none'),'Reduced motion was not observed');
    assert.ok(audit.samples.some(s=>s.phase==='output_preview'&&s.reduced&&s.animation==='none'),'No real processed-preview preparation phase');
    const mobileStart=audit.samples.findIndex(s=>s.reduced&&s.phase==='validate');
    const mobileEnd=audit.samples.findIndex((s,i)=>i>mobileStart&&s.phase==='complete');
    const mobileRun=audit.samples.slice(mobileStart,mobileEnd+1);
    assert.ok(mobileRun.length>3&&mobileRun.every(s=>s.sourceSame===true),'Mobile source preview replaced');
    assert.ok(mobileRun.every(s=>JSON.stringify(s.rects)===JSON.stringify(mobileRun[0].rects)),'Mobile processing layout shifted');
    assert.ok(mobileRun.every(s=>s.scrollY===mobileRun[0].scrollY),'Mobile processing scroll changed');
    assert.equal(report.errors.length,0);
    assert.equal(report.external.length,0);
    if(process.env.AXE_PATH)assert.ok(report.axe.every(r=>r.violations.length===0),'axe violations');
    console.log('B17 audit PASS',JSON.stringify({evidence,samples:audit.samples.length,announcements:audit.announcements.length,maxNative:audit.maxNative,maxBars:audit.maxBars,focusAfter:report.focusAfter,axe:report.axe}));
  } finally {
    if(page)Object.assign(report,await page.evaluate(()=>window.vppAudit||{}).catch(()=>({})));
    fs.writeFileSync(path.join(evidence,'browser.json'),JSON.stringify(report,null,2));
    await browser.close();
    console.log('B17 evidence:',evidence);
  }
}
run().catch(e=>{console.error(e);process.exitCode=1});

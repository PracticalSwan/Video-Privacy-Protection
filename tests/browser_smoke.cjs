// Opt-in actual browser regression: run app.py first; use existing Playwright.
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const root = path.resolve(__dirname, '..');
const url = process.env.B06_URL || 'http://127.0.0.1:7860';
const device = process.env.B06_DEVICE || 'CUDA';
const source = path.join(root,'samples','raw','b04_crew1_cfr.mp4');
function probe(p) {
  return JSON.parse(execFileSync('ffprobe',['-v','error','-count_frames','-show_streams','-of','json',p],{encoding:'utf8'})).streams;
}
async function run() {
 const tmp = fs.mkdtempSync(path.join(os.tmpdir(),'vpp-browser-'));
 const browser = await chromium.launch({channel:'chrome',headless:process.env.HEADED !== '1'});
 try {
  const page = await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
  const errors = [], external = [];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(/^https?:/.test(r.url()) && !r.url().startsWith(url+'/')) external.push(r.url());});
  const status = page.locator('#status');
  const stats = page.locator('#stats');
  const upload = page.locator('#upload input[type=file]');
  const button = page.locator('#process');
  const download = page.locator('#download');
  async function waitStatus(pattern) {await page.waitForFunction(p=>new RegExp(p).test(document.querySelector('#status')?.innerText||''),pattern,{timeout:180000});}
  async function choose(file) {
    if (!(await upload.count())) {
      await page.locator('#upload button').first().click();
      await upload.waitFor({state:'attached'});
      await waitStatus('Upload a video');
    }
    await upload.setInputFiles(file);
    await page.waitForFunction(()=>!document.querySelector('#upload input[type=file]'),null,{timeout:30000});
    await waitStatus('Ready to process|Processing failed');
    await button.waitFor({state:'visible'});
  }
  async function process() {await button.click(); await waitStatus('Complete\.|Processing failed'); console.log('STATUS',await status.innerText());}
  async function checkVideo(id) {
    const v=page.locator('#'+id+' video'); await v.waitFor({timeout:30000});
    await v.evaluate(e=>{e.muted=true;return e.play()});
    await page.waitForFunction(id=>{const e=document.querySelector('#'+id+' video');return e&&e.readyState>=2&&e.currentTime>0.15&&!e.error},id,{timeout:30000});
    await v.evaluate(e=>{e.pause();e.currentTime=0.5});
    return await v.evaluate(e=>({width:e.videoWidth,height:e.videoHeight,duration:e.duration}));
  }
  await page.goto(url); await button.waitFor({timeout:30000});
  assert.equal(await download.isDisabled(),true);
  assert.equal(await button.isDisabled(),true);
  console.log('Missing input disabled');
  await choose(source);assert.equal(await button.isEnabled(),true);await checkVideo('original');await process();assert.match(await status.innerText(),/Complete/);
  assert.match(await stats.textContent(),/Frames24/);assert.match(await stats.textContent(),new RegExp('Device'+device));
  // A real multi-person clip must exercise independent face detection.
  const counts=await stats.textContent();
  assert.ok(Number(counts.match(/Person detections: (\d+)/)[1])>24,'No multiple-person detection evidence');
  assert.ok(Number(counts.match(/Face regions: (\d+)/)[1])>0,'No face-derived regions');
  assert.ok(!counts.includes('Fallback regions:'),'Obsolete fallback statistic');
  const before=await checkVideo('original'),after=await checkVideo('processed');
  assert.deepEqual(before,{width:640,height:360,duration:2});assert.deepEqual(after,before);
  const [file]=await Promise.all([page.waitForEvent('download',{timeout:30000}),download.click()]);
  const saved=path.join(tmp,'download.mp4');await file.saveAs(saved);
  const streams=probe(saved);assert.equal(streams.length,1);assert.equal(streams[0].codec_name,'h264');assert.equal(streams[0].nb_read_frames,'24');assert.equal(streams[0].avg_frame_rate,'12/1');
  assert.equal(streams[0].width,640);assert.equal(streams[0].height,360);
  console.log('Verified browser playback and downloaded MP4',after,streams[0].nb_read_frames);console.log('STATS',await stats.textContent());
  if(device==='CUDA') await page.screenshot({path:path.join(tmp,'success.png'),fullPage:true});
  // Replace the successful result with a corrupt upload; no stale download.
  await choose({name:'corrupt.mp4',mimeType:'video/mp4',buffer:Buffer.from('invalid media')});
  assert.equal(await download.isDisabled(),true);assert.equal(await button.isDisabled(),true);assert.match(await status.innerText(),/Processing failed/);assert.equal(await download.isDisabled(),true);
  if(device==='CUDA') await page.screenshot({path:path.join(tmp,'error.png'),fullPage:true});
  console.log('Corrupt input rejected, download cleared');
  if(device==='CUDA') {
    for (const [extension,codec] of [['avi','mpeg4'],['mov','copy'],['mkv','copy']]) {
      const input=path.join(tmp,'comparison clip.'+extension);
      execFileSync('ffmpeg',['-v','error','-n','-i',source,'-map','0:v:0','-c:v',codec,'-an',input]);
      await choose(input);await process();assert.match(await status.innerText(),/Complete/);
      assert.deepEqual(await checkVideo('original'),{width:640,height:360,duration:2});
      assert.deepEqual(await checkVideo('processed'),{width:640,height:360,duration:2});
      assert.match(await stats.textContent(),/Frames24/);
      const [file2]=await Promise.all([page.waitForEvent('download',{timeout:30000}),download.click()]);
      const output=path.join(tmp,extension+'-download.mp4');await file2.saveAs(output);
      const [video]=probe(output);
      assert.equal(video.codec_name,'h264');assert.equal(video.nb_read_frames,'24');assert.equal(video.avg_frame_rate,'12/1');
      assert.equal(video.width,640);assert.equal(video.height,360);
      assert.equal(probe(output).length,1);
      console.log(extension.toUpperCase()+' upload, original/processed playback and full download verified');
    }
    const odd=path.join(tmp,'odd vfr.mp4');
    execFileSync('ffmpeg',['-v','error','-n','-f','lavfi','-i','testsrc=size=161x121:rate=10','-frames:v','6','-vf',"setpts='if(lt(N,3),N,N+2)/10/TB'",'-fps_mode','vfr','-c:v','libx264','-pix_fmt','yuv444p',odd]);
    await choose(odd);await process();assert.match(await status.innerText(),/Complete/);
    assert.match(await stats.textContent(),/Frames6/);
    assert.equal((await checkVideo('original')).width,162);
    assert.equal((await checkVideo('processed')).height,122);
    const [file3]=await Promise.all([page.waitForEvent('download',{timeout:30000}),download.click()]);
    const oddOut=path.join(tmp,'odd-download.mp4');await file3.saveAs(oddOut);
    const oddStream=probe(oddOut)[0];assert.equal(oddStream.width,161);assert.equal(oddStream.height,121);assert.equal(oddStream.nb_read_frames,'6');
    function timeline(p){return JSON.parse(execFileSync('ffprobe',['-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',p],{encoding:'utf8'})).frames.map(f=>f.best_effort_timestamp_time);}
    assert.deepEqual(timeline(oddOut),timeline(odd));
    console.log('Odd-size VFR upload, padded browser previews and exact source-size/timeline download verified');

    await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(tmp,'mobile.png'),fullPage:true});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+2),'mobile horizontal overflow');
  }
  if(device==='CPU') {
    const withAudio=path.join(tmp,'audio input.mp4');
    execFileSync('ffmpeg',['-v','error','-n','-i',source,'-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=2','-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac',withAudio]);
    await choose(withAudio);
    await page.locator('#audio input').check();
    await waitStatus('Ready to process');
    await process();assert.match(await status.innerText(),/Complete/);assert.match(await stats.textContent(),/Audio: preserved/);
    const [audioDownload]=await Promise.all([page.waitForEvent('download',{timeout:30000}),download.click()]);
    const audioPath=path.join(tmp,'audio-output.mp4');await audioDownload.saveAs(audioPath);
    const audioStreams=probe(audioPath);assert.equal(audioStreams.length,2);assert.equal(audioStreams[0].nb_read_frames,'24');assert.equal(audioStreams[1].codec_name,'aac');
    console.log('CPU audio UI: AAC verified',audioStreams[1].sample_rate,audioStreams[1].duration);
    await page.locator('#intensity input[type=number]').fill('2');await page.locator('#intensity input[type=number]').press('Tab');
    await waitStatus('Settings changed');assert.equal(await download.isDisabled(),true);assert.equal(await page.locator('#original video').count(),1);
    console.log('Changed blur strength clears prior output');
  }
  console.log('Page errors:',JSON.stringify(errors));console.log('External requests:',JSON.stringify([...new Set(external)]));assert.equal(errors.length,0);assert.equal(external.length,0,'Unexpected external browser request');
 } finally {await browser.close();console.log('Local browser evidence:',tmp);}
}
run().catch(e=>{console.error(e);process.exitCode=1});

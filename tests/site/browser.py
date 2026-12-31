#!/usr/bin/env python3
"""Physical Chromium GPU test of the public site, real Wasm, downloads and stop UI."""
import argparse
import base64
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/webgpu'))
from browser_session import Browser

READY="""const done=arguments[arguments.length-1],until=Date.now()+30000;
const check=()=>{const text=document.getElementById('capability-details')?.textContent;
 if(text&&text!=='Checking…')return done('ready');
 if(Date.now()>until)return done({error:document.getElementById('phase')?.textContent});setTimeout(check,100);};check();"""
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--site',type=Path,default=ROOT/'site/dist');p.add_argument('--url',help='Optional running Wrangler dev URL');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((args.site/'manifest.json').read_text());(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with Browser(args.site,out/'chromedriver.log',page=args.url or 'index.html',ready_script=READY) as browser:
        def js(source):return browser.execute('const done=arguments[arguments.length-1];'+source)
        info=js("done({capabilities:JSON.parse(document.getElementById('capability-details').textContent),disabled:document.getElementById('run').disabled});")
        assert info['disabled'];assert info['capabilities']['supported'],info
        js("if(!document.getElementById('gpu').value)document.getElementById('gpu').value='Browser GPU integration test (local only)';document.getElementById('extrapolate').click();document.getElementById('run').click();done(true);")
        deadline=time.monotonic()+240
        while True:
            state=js("done({state:document.getElementById('run-state').textContent,phase:document.getElementById('phase').textContent,count:document.getElementById('measured-count').textContent});")
            print(json.dumps(state),flush=True)
            if state['state']!='Running':break
            assert time.monotonic()<deadline,state;time.sleep(3)
        result=js("done(JSON.parse(localStorage.getItem('vurigami:last-run')));")
        assert result['status']=='complete',result;assert len(result['cases'])==10;assert not result['visibilityInterrupted']
        for case in result['cases']:
            r=case['response']['result'];assert sum(r['window_ns'])>=500000000;assert r['correctness_before']['guards_ok'] and r['correctness_after']['guards_ok'];assert all(isinstance(x,str) for t in r['timestamp_ticks_ns'] for x in t)
        (out/'run.json').write_text(json.dumps(result,indent=2)+'\n')
        (out/'desktop.png').write_bytes(base64.b64decode(browser.request('GET',browser.base+'/screenshot')))
        downloads=out/'downloads';downloads.mkdir()
        browser.request('POST',browser.base+'/goog/cdp/execute',{'cmd':'Browser.setDownloadBehavior','params':{'behavior':'allow','downloadPath':str(downloads)}})
        js("document.getElementById('download').click();done(true);")
        downloaded=downloads/f'vurigami-{result["id"]}.json';deadline=time.monotonic()+10
        while not downloaded.exists() and time.monotonic()<deadline:time.sleep(.1)
        assert json.loads(downloaded.read_text())['id']==result['id']
        browser.request('POST',browser.base+'/window/rect',{'width':390,'height':844})
        mobile=js("done({width:innerWidth,scroll:document.documentElement.scrollWidth,submitDisabled:document.getElementById('submit').disabled});")
        assert mobile['scroll']<=mobile['width']+1,mobile;assert mobile['submitDisabled'];(out/'mobile.png').write_bytes(base64.b64decode(browser.request('GET',browser.base+'/screenshot')))
        browser.request('POST',browser.base+'/window/rect',{'width':1280,'height':1000})
        js("document.getElementById('run').click();done(true);")
        original=browser.request('GET',browser.base+'/window')
        other=browser.request('POST',browser.base+'/window/new',{'type':'tab'})['handle']
        browser.request('POST',browser.base+'/window',{'handle':other});time.sleep(.5)
        browser.request('POST',browser.base+'/window',{'handle':original})
        deadline=time.monotonic()+30
        while True:
            count=js("done(Number(document.getElementById('measured-count').textContent));")
            if count>0:break
            assert time.monotonic()<deadline;time.sleep(.2)
        js("document.getElementById('stop').click();done(true);")
        deadline=time.monotonic()+45
        while js("done(document.getElementById('run-state').textContent);")=='Running':assert time.monotonic()<deadline;time.sleep(.5)
        stopped=js("done(JSON.parse(localStorage.getItem('vurigami:last-run')));");assert stopped['status']=='stopped';assert len(stopped['cases'])<10;assert stopped['visibilityInterrupted']
        (out/'stopped.json').write_text(json.dumps(stopped,indent=2)+'\n')
        browser.request('POST',browser.base+'/goog/cdp/execute',{'cmd':'Page.addScriptToEvaluateOnNewDocument','params':{'source':"Object.defineProperty(navigator,'gpu',{get:()=>undefined,configurable:true});"}})
        browser.request('POST',browser.base+'/refresh',{})
        assert browser.execute(READY)=='ready'
        unsupported=js("done({report:JSON.parse(localStorage.getItem('vurigami:last-run')),runDisabled:document.getElementById('run').disabled,downloadDisabled:document.getElementById('download').disabled});")
        assert unsupported['runDisabled'] and not unsupported['downloadDisabled'];assert unsupported['report']['status']=='unsupported'
        (out/'capability-report.json').write_text(json.dumps(unsupported['report'],indent=2)+'\n')
        (out/'summary.json').write_text(json.dumps({'status':'PASS','browser':browser.version,'cases':len(result['cases']),'download':True,'mobile':mobile,'stopped_cases':len(stopped['cases']),'hidden_tab_detected':True,'unsupported_path':True},indent=2)+'\n')
        print((out/'summary.json').read_text(),flush=True)
if __name__=='__main__':main()

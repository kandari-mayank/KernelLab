const assert = require('node:assert/strict');
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const {pathToFileURL} = require('node:url');
const {spawn} = require('node:child_process');
const profile = fs.mkdtempSync(path.join(os.tmpdir(),'kernellab-browser-'));
const proc = spawn(process.env['ProgramFiles']+'/Google/Chrome/Application/chrome.exe',
    ['--headless','--disable-gpu','--disable-background-networking','--no-first-run','--no-default-browser-check',
     '--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--user-data-dir='+profile,pathToFileURL(path.resolve('index.html')).href],
    {windowsHide:true,stdio:'ignore'});
const delay = ms => new Promise(r=>setTimeout(r,ms));
(async()=>{
    let port;
    for(let i=0;i<100&&!port;i++){
        await delay(100);
        try{port=Number(fs.readFileSync(path.join(profile,'DevToolsActivePort'),'utf8').split('\n')[0]);}catch{}
    }
    assert.ok(port,'Chrome startup');
    const targets = await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
    const target = targets.find(t=>t.url.endsWith('index.html'));
    assert.ok(target,'offline index.html');
    const ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise(r=>ws.addEventListener('open',r,{once:true}));
    let id=0;
    const pending=new Map();
    ws.onmessage=e=>{const m=JSON.parse(e.data); if(pending.has(m.id)){pending.get(m.id)(m.result);pending.delete(m.id)}};
    function call(method,params={}){const k=++id;return new Promise(r=>{pending.set(k,r);ws.send(JSON.stringify({id:k,method,params}));});}
    async function read(expression){
        const result=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
        if(result.exceptionDetails)throw Error(result.result.description);
        return result.result.value;
    }
    for(let i=0;i<60&&!await read("typeof el==='function' && typeof state!=='undefined' && document.readyState==='complete'");i++) await delay(100);
    console.log(await read("[location.href, document.title,document.body?.innerText.slice(0,160)]"));
    assert.equal(await read("el('modePill').textContent"),'MEASURED GPU · FP16');
    const finalData=JSON.parse(fs.readFileSync('final_results/summary.json','utf8'));
    assert.deepEqual(await read('benchmarkData.final'),finalData);
    assert.equal(await read("el('finalPolicies').rows.length"),8);
    assert.ok(await read("!el('finalOverview').hidden && document.body.textContent.includes('Offline evidence viewer')"));
    const csv = fs.readFileSync('measurements.csv','utf8').replaceAll('\r\n','\n');
    assert.equal(await read('benchmarkData.gpuCsv'),csv);
    function records(file){let [head,...rows]=fs.readFileSync(file,'utf8').trim().split(/\r?\n/);let cols=head.split(',');return rows.map(row=>Object.fromEntries(row.split(',').map((v,i)=>[cols[i],v])));}
    const folds = records('comparison.csv');
    async function checkGPU(){
        for(const fold of folds){
            const key=[fold.M,fold.N,fold.K].join(',');
            for(const [strategy,field,idField,count] of [['predict','selected_us','selected_config',3],['fixed','fixed_us','fixed_config',1],['exhaustive','oracle_us','oracle_config',12]]){
                const values=await read(`el('preset').value=${JSON.stringify(key)};el('preset').dispatchEvent(new Event('change'));el('objective').value='${strategy}';el('objective').dispatchEvent(new Event('change'));[el('statLatency').textContent,el('statSearch').textContent,el('selSub').textContent,state.shortlist.join(';'),el('statSpeedup').textContent,el('configRows').rows.length]`);
                assert.equal(values[0],Number(fold[field]).toFixed(2)+' µs');assert.equal(values[1],count+' / 12');
                assert.ok(values[2].includes(fold[idField]));assert.equal(values[3],fold.shortlist_configs);
                assert.equal(values[4],(fold.fixed_us/fold[field]).toFixed(2)+'×');assert.equal(values[5],12);
            }
        }
    }
    await checkGPU();
    async function upload(name,content){
        await read(`(async()=>{const transfer=new DataTransfer();transfer.items.add(new File([${JSON.stringify(content)}],${JSON.stringify(name)}));el('importFile').files=transfer.files;el('importFile').dispatchEvent(new Event('change'));while(el('importFile').files.length)await new Promise(r=>setTimeout(r,5));})()`);
    }
    await upload('sweep.csv',csv);assert.equal(await read('gpuSource'),'sweep.csv');await checkGPU();
    await read("el('resetBtn').click()");assert.equal(await read('gpuSource'),'measurements.csv');
    const cpu = records('cpu_measurements.csv');
    assert.equal(cpu.length,12);
    assert.deepEqual(await read('benchmarkData.cpu'),cpu);
    await read("el('cpuTab').click()");
    assert.equal(await read("el('gpuView').hidden && !el('cpuView').hidden"),true);
    const cells=await read("Array.from(el('cpuRows').rows,tr=>Array.from(tr.cells,td=>td.textContent))");
    const native=JSON.parse(fs.readFileSync('cpu_results_final/summary.json','utf8'));
    assert.deepEqual(await read('benchmarkData.cpuNative'),native);
    assert.ok(await read("!el('nativeCpuView').hidden && [...el('nativeCpuView').querySelectorAll('img')].every(i=>i.complete && i.naturalWidth>0)"));
    for (const [i,shape] of native.shapes.entries()) {
        await read(`el('nativeCpuShape').value='${i}';el('nativeCpuShape').dispatchEvent(new Event('change'))`);
        const configs=await read("Array.from(el('nativeCpuConfigs').rows,tr=>Array.from(tr.cells,td=>td.textContent))");
        assert.equal(configs.length,21);
        for(const row of configs)assert.equal(row[3],shape.by_config_us[row[0]].toFixed(2));
        for(const policy of ['fixed','heuristic','random','exhaustive']) {
            await read(`el('nativeCpuPolicy').value='${policy}';el('nativeCpuPolicy').dispatchEvent(new Event('change'))`);
            const rs=native.comparisons.filter(r=>r.shape.join(',')===shape.shape.join(',') && r.policy.split('-')[0]===policy);
            const actual=await read("Array.from(el('nativeCpuPolicies').rows,tr=>Array.from(tr.cells,td=>td.textContent))");
            if(shape.split==='train')assert.equal(actual.length,1);
            else assert.deepEqual(actual,rs.map(r=>[r.trial+' / '+r.policy,r.selected,r.latency_us.toFixed(2),r.speedup.toFixed(2)+'×',String(r.candidates),r.tuning_ms.toFixed(2)]));
        }
    }
    console.log('PASS native CPU: all 14 workloads, 21 configurations, all held-out policies, source JSON and three plots.');
    for (const [i,row] of cpu.entries()){
        const one=cpu.find(r=>r.M===row.M&&r.threads==='1');
        assert.deepEqual(cells[i],[[row.M,row.N,row.K].join(' × '),row.threads,Number(row.latency_us).toFixed(2),(one.latency_us/row.latency_us).toFixed(2)+'×',Number(row.max_abs_error).toExponential(2)]);
        assert.equal(row.precision,'fp32');assert.ok(Number(row.max_abs_error)<0.0005);
    }
    await read("el('demoTab').click()");
    assert.ok(await read("el('cpuView').hidden && el('modePill').textContent.includes('SYNTHETIC') && [...document.querySelectorAll('.stat .k')].every(e=>e.dataset.source==='SYNTHETIC DEMO')"));
    const bad=csv.replace('config_id,bm','source,config_id,bm').replaceAll(',fp16,C',',fp16,synthetic,C');
    await upload('synthetic.csv',bad);assert.ok(await read("el('notice').textContent.includes('Invalid') && mode==='demo'"));
    await upload('cpu.csv',fs.readFileSync('cpu_measurements.csv','utf8'));assert.ok(await read("el('notice').textContent.includes('GPU CSV') && mode==='demo'"));
    await read("el('m').value=0;el('m').dispatchEvent(new Event('change'))");assert.equal(await read("el('gpuView').querySelector('.stats').hidden"),true);
    await read("el('gpuTab').click()");assert.equal(await read("el('gpuView').querySelector('.stats').hidden"),false);
    const inference = Object.fromEntries(['mlp','tuning','fusion'].map(k=>[k,JSON.parse(fs.readFileSync('inference_results/'+k+'.json','utf8'))]));
    assert.deepEqual(await read("benchmarkData.inference"),inference);
    await read("el('inferenceTab').click()");
    assert.ok(await read("!el('inferenceView').hidden && el('cpuView').hidden && el('gpuView').hidden && el('modePill').textContent==='MEASURED INFERENCE'"));
    for(const [i,r] of inference.mlp.cases.entries()){
        const vals=await read(`el('mlpBatch').value='${i}';el('mlpBatch').dispatchEvent(new Event('change'));[...document.querySelectorAll('#mlpWallBars .num,#mlpDeviceBars .num')].map(e=>e.textContent)`);
        assert.deepEqual(vals,[r.end_to_end_us.pytorch,r.end_to_end_us.kernellab,r.device_us.pytorch,r.device_us.kernellab].map(x=>x.toFixed(2)+' µs'));
    }
    for(const [i,c] of inference.tuning.cases.entries()){
        const vals=await read(`el('liveShape').value='${i}';el('liveShape').dispatchEvent(new Event('change'));Array.from(el('liveRows').rows,tr=>Array.from(tr.cells,td=>td.textContent))`);
        for(const cells of vals){
            const r=c.strategies.find(s=>s.strategy===cells[0]);
            assert.deepEqual(cells,[r.strategy,r.selected,String(r.candidates),(r.tuning_wall_ms/1000).toFixed(2),(r.worker_wall_ms/1000).toFixed(2),r.score_us.toFixed(2),r.speedup_vs_fixed.toFixed(2)+'×',r.regret_pct.toFixed(1)+'%']);
        }
    }
    assert.equal(await read("el('fusionRows').rows.length"),3);
    for(const shape of [...new Set(finalData.gpuTrials.map(r=>r.shape.join(',')))]) {
        for(const policy of ['fixed','forest','random','exhaustive']) {
            await read(`el('finalGpuShape').value='${shape}';el('finalGpuPolicy').value='${policy}';el('finalGpuShape').dispatchEvent(new Event('change'))`);
            const expected=finalData.gpuTrials.filter(r=>r.shape.join(',')===shape && r.policy.split('-')[0]===policy);
            const cells=await read("Array.from(el('finalGpuRows').rows,tr=>Array.from(tr.cells,td=>td.textContent))");
            assert.deepEqual(cells,expected.map(r=>[r.trial+' / '+r.policy,r.selected,r.latency_us.toFixed(2),
                (2*r.shape.reduce((a,b)=>a*b,1)/r.latency_us/1000).toFixed(2),String(r.candidates),r.tuning_ms.toFixed(2)]));
        }
    }
    console.log('PASS final overview and all 16 repeated GPU workloads x 4 policies, including throughput and actual tuning time.');
    assert.deepEqual(await read('benchmarkData.repeated'),JSON.parse(fs.readFileSync('robust_results/summary.json','utf8')));
    assert.equal(await read("el('repeatedPolicies').rows.length"),4);
    assert.ok(await read("!el('repeatedView').hidden && [...el('repeatedView').querySelectorAll('img')].every(i=>i.complete && i.naturalWidth>0)"));
    console.log('PASS repeated study: summary data, policy rows and plots.');
    await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1000,deviceScaleFactor:1,mobile:false});
    await read("el('cpuTab').click();el('nativeCpuView').scrollIntoView()");
    const screenshot=await call('Page.captureScreenshot',{format:'png'});
    fs.writeFileSync('final_results/dashboard.png',Buffer.from(screenshot.data,'base64'));
    await call('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:false});
    await read("el('cpuTab').click()");
    assert.ok(await read("document.documentElement.scrollWidth<=document.documentElement.clientWidth"));
    await read("el('inferenceTab').click()");
    assert.ok(await read("document.documentElement.scrollWidth<=document.documentElement.clientWidth"));
    await read("el('demoTab').click()");assert.ok(await read("el('inferenceView').hidden && mode==='demo'"));
    assert.equal(await read("el('finalOverview').hidden"),true);
    console.log('PASS measured inference: 2 MLP bar sets, all 16 live policies, fusion rows, narrow layout and source isolation.');
    console.log('PASS offline Chrome: bundled and imported GPU: 4 folds x 3 strategies each; 12 CPU rows; demo labels, invalid inputs and return to measured mode.');
    ws.send(JSON.stringify({id:++id,method:'Browser.close'}));ws.close();
})().catch(e=>{console.error(e);proc.kill();process.exitCode=1;});

'use strict';

const demoPresets = el('preset').innerHTML;
let mode = 'gpu';
let gpuRows = importGpuCsv(benchmarkData.gpuCsv);
let gpuSource = 'measurements.csv';
let imported = false;
let state = null;

function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return (sorted[mid] + sorted[Math.floor((sorted.length - 1) / 2)]) / 2;
}

function importGpuCsv(text) {
    // Benchmark fields are single-line. Support quoted device names and doubled quotes.
    function fields(line) {
        const parts = [];
        let field = '', quoted = false;
        for (let i = 0; i < line.length; i++) {
            if (line[i] === '"') {
                if (quoted && line[i + 1] === '"') { field += '"'; i++; }
                else quoted = !quoted;
            } else if (line[i] === ',' && !quoted) {
                parts.push(field.trim());
                field = '';
            } else field += line[i];
        }
        if (quoted) throw Error('Unclosed quote in CSV.');
        parts.push(field.trim());
        return parts;
    }
    const lines = text.trim().split(/\r?\n/);
    const names = fields(lines.shift());
    const required = ['M','N','K','device','precision','config_id','bm','bn','bk','warps','stages',
        'latency_us','torch_latency_us','max_abs_error'];
    if (!required.every(name => names.includes(name))) throw Error('Choose the GPU CSV written by real_benchmark.py.');
    const groups = new Map();
    const definitions = new Map();
    let device;
    for (const [i, line] of lines.entries()) {
        if (!line.trim()) continue;
        const cells = fields(line);
        const row = Object.fromEntries(names.map((name, j) => [name, cells[j]]));
        const invalid = () => Error('Invalid GPU FP16 measurement on CSV line ' + (i + 2) + '.');
        if (cells.length !== names.length || row.precision !== 'fp16' || !row.device ||
            (names.includes('source') && row.source !== 'measured') || !/^C\d+$/.test(row.config_id)) throw invalid();
        device ??= row.device;
        if (device !== row.device) throw Error('Import measurements from one GPU at a time.');
        for (const name of ['M','N','K','bm','bn','bk','warps','stages','latency_us','torch_latency_us','max_abs_error']) {
            if (!row[name]) throw invalid();
            row[name] = Number(row[name]);
            if (!Number.isFinite(row[name]) || (name === 'max_abs_error' ? row[name] < 0 : row[name] <= 0)) throw invalid();
        }
        const settings = ['bm','bn','bk','warps','stages'];
        if (!['M','N','K',...settings].every(key => Number.isSafeInteger(row[key]))) throw invalid();
        row.id = row.config_id;
        const signature = settings.map(key => row[key]).join(',');
        if (definitions.has(row.id) && definitions.get(row.id) !== signature) throw Error('Inconsistent settings for ' + row.id);
        definitions.set(row.id, signature);
        const key = shapeKey(row);
        if (!groups.has(key)) groups.set(key, {configs: new Map(), references: []});
        const group = groups.get(key);
        group.references.push(row.torch_latency_us);
        if (!group.configs.has(row.id)) group.configs.set(row.id, {row, times: []});
        group.configs.get(row.id).times.push(row.latency_us);
    }
    if (!groups.size) throw Error('The GPU CSV has no measurements.');
    return [...groups.values()].flatMap(group => {
        const reference = median(group.references);
        return [...group.configs.values()].map(({row, times}) => ({
            ...row, latency_us: median(times), torch_latency_us: reference
        }));
    });
}

function trainingRank(shape) {
    // Only other shapes enter the ranker. Match analyze_results.py's distance and tie breaks.
    const groups = new Map();
    for (const row of gpuRows) {
        const key = shapeKey(row);
        if (key === shapeKey(shape)) continue;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(row);
    }
    const neighbors = [...groups.values()].map(rows => {
        const r = rows[0];
        const distance = Math.hypot(...['M','N','K'].map(k => Math.log2(r[k]) - Math.log2(shape[k])));
        return {r, distance, rows};
    }).sort((a,b) => a.distance-b.distance || a.r.M-b.r.M || a.r.N-b.r.N || a.r.K-b.r.K);
    const scores = new Map();
    if (neighbors.length >= 2) {
        for (const neighbor of neighbors.slice(0, 3)) {
            const weight = 1 / (0.25 + neighbor.distance);
            for (const row of neighbor.rows) {
                const score = scores.get(row.id) ?? {sum: 0, weight: 0};
                score.sum += weight * Math.log(row.latency_us / row.torch_latency_us);
                score.weight += weight;
                scores.set(row.id, score);
            }
        }
    }
    const score = id => scores.get(id).sum / scores.get(id).weight;
    return {
        ranked: [...scores.keys()].sort((a,b) => score(a)-score(b) || compareId(a,b)),
        known: new Set([...groups.values()].flat().map(r => r.id))
    };
}

function compareId(a,b) { return a < b ? -1 : a > b ? 1 : 0; }
function byLatency(a,b) { return a.latency_us - b.latency_us || compareId(a.id,b.id); }

function compute() {
    const shape = shapeFromInputs();
    const demo = mode === 'demo';
    let rows, ranked, reference, complete;
    if (demo) {
        const training = refs.flatMap(([M,N,K]) => configs.map(c => {
            const s = {M,N,K,precision:shape.precision};
            return {...s, id:c.id, latency_us:syntheticCost(s,c)};
        }));
        rows = configs.map(c => ({...c, latency_us:syntheticCost(shape,c)}));
        ranked = configs.map(c => ({id:c.id, pred:estimate(shape,c,training)}))
            .sort((a,b) => a.pred-b.pred || compareId(a.id,b.id)).map(r => r.id);
        reference = Math.min(...rows.map(r => r.latency_us)) * (1.01 + 0.08*Math.sin(Math.log2(shape.M*shape.N*shape.K)));
        complete = true;
    } else {
        const training = trainingRank(shape);
        ranked = training.ranked;
        rows = gpuRows.filter(row => shapeKey(row) === shapeKey(shape));
        if (!rows.length) throw Error('Select a measured shape from the workload menu.');
        reference = rows[0].torch_latency_us;
        complete = [...training.known, 'C04'].every(id => rows.some(r => r.id === id));
    }
    const shortlist = ranked.slice(0,3);
    const fixed = rows.find(r => r.id === 'C04');
    const oracle = [...rows].sort(byLatency)[0];
    const learned = complete && shortlist.length === 3
        ? shortlist.map(id => rows.find(r => r.id === id)).reduce((a,b) => a.latency_us <= b.latency_us ? a : b)
        : null;
    const strategy = el('objective').value;
    const selected = {fixed, exhaustive:oracle, predict:learned}[strategy];
    const count = {fixed:fixed ? 1 : null, exhaustive:rows.length, predict:learned ? 3 : null}[strategy];
    return {shape,rows,ranked,shortlist,fixed,oracle,learned,reference,strategy,selected,count};
}

function displayBars(result) {
    const {fixed,oracle,learned,reference} = result;
    const bars = [
        ['Fixed C04',fixed?.latency_us,'var(--gold)'],
        ['Exhaustive '+oracle.id,oracle.latency_us,'var(--violet)'],
        ['Top-3 '+(learned?.id ?? ''),learned?.latency_us,'var(--aqua)'],
        ['PyTorch '+result.shape.precision.toUpperCase(),reference,'var(--blue)']
    ];
    const max = Math.max(...bars.map(b => b[1] ?? 0));
    el('bars').innerHTML = bars.map(([name,us,color]) => `<div class="barrow"><div class="barname">${name}</div>
        <div class="bartrack"><div class="barfill" style="background:${color};width:${100*(us ?? 0)/max}%"></div></div>
        <div class="num">${us == null ? 'N/A' : fmt(us)+' µs'}</div></div>`).join('');
}

function render() {
    state = null;
    el('notice').textContent = '';
    try { state = compute(); }
    catch (error) {
        el('notice').textContent = error.message;
        el('gpuView').querySelector('.stats').hidden = true;
        el('gpuView').querySelector('.contentgrid').hidden = true;
        return;
    }
    el('gpuView').querySelector('.stats').hidden = false;
    el('gpuView').querySelector('.contentgrid').hidden = false;
    const {shape,rows,ranked,shortlist,fixed,oracle,selected,count,strategy} = state;
    const demo = mode === 'demo';
    const source = demo ? 'SYNTHETIC DEMO' : 'MEASURED GPU';
    for (const label of document.querySelectorAll('.stat .k')) label.dataset.source = source;
    const workload = [shape.M, shape.N, shape.K].join(' × ');
    el('dataBadge').textContent = source;
    el('viewSubtitle').textContent = demo ? 'Explore modeled workloads and synthetic kernel timings.' : gpuRows[0].device + ' · ' + gpuSource;
    el('statLatency').textContent = selected ? fmt(selected.latency_us)+' µs' : 'N/A';
    el('statLatencyMeta').textContent = (selected?.id ?? 'Unavailable')+' · '+workload;
    el('statSpeedup').textContent = fixed && selected ? fmt(fixed.latency_us/selected.latency_us)+'×' : 'N/A';
    el('fixedMeta').textContent = fixed ? 'C04 baseline · '+fmt(fixed.latency_us)+' µs' : 'C04 unavailable';
    el('statSearch').textContent = count == null ? 'N/A' : count+' / '+rows.length;
    el('statSearchMeta').textContent = demo ? 'Modeled candidate trials' : 'Replayed candidate trials';
    el('statGap').textContent = selected ? fmt((selected.latency_us/oracle.latency_us-1)*100,2)+'%' : 'N/A';
    el('selBadge').textContent = {fixed:'FIXED', predict:'TOP 3', exhaustive:'EXHAUSTIVE'}[strategy];
    el('selSub').textContent = source+' · '+(selected?.id ?? 'Unavailable')+' · '+shape.precision.toUpperCase();
    for (const [id,key] of Object.entries({selBm:'bm',selBn:'bn',selBk:'bk',selWarps:'warps',selStages:'stages'})) {
        el(id).textContent = selected?.[key] ?? '—';
    }
    el('selGrid').textContent = selected ? Math.ceil(shape.M/selected.bm)+' × '+Math.ceil(shape.N/selected.bn) : '—';
    el('explanation').textContent = !selected ? 'Comparison unavailable. Check the fixed baseline, training shapes and completeness of the sweep.'
        : strategy === 'fixed' ? 'C04 is chosen in advance. One configuration is evaluated.'
        : strategy === 'exhaustive' ? 'All '+rows.length+' available configurations are compared.'
        : 'Predicted order: '+shortlist.join(' → ')+'. Fastest of these three: '+selected.id+'.';
    displayBars(state);
    el('barNote').textContent = demo ? 'All bars are synthetic, including the PyTorch reference.' : 'FP16 execution latency from the GPU sweep. Lower is better.';
    el('observedHeader').textContent = (demo ? 'Synthetic' : 'Measured GPU')+' (µs)';
    el('tableSub').textContent = source+' · '+workload+' · sorted by latency';
    el('configRows').innerHTML = [...rows].sort(byLatency).map((r,i) => {
        const rank = ranked.indexOf(r.id);
        const status = r.id === selected?.id ? 'Selected' : strategy === 'exhaustive' ? 'Evaluated'
            : strategy === 'predict' && state.learned && shortlist.includes(r.id) ? 'Shortlisted' : '—';
        return `<tr class="${r.id===selected?.id?'best':''}"><td>${i+1}</td><td>${r.id}</td>
          <td>${r.bm} × ${r.bn} × ${r.bk}</td><td>${r.warps}</td><td>${r.stages}</td>
          <td>${rank<0?'—':rank+1}</td><td>${fmt(r.latency_us)}</td><td>${status}</td></tr>`;
    }).join('');
    el('dataHint').textContent = demo ? 'Every GPU metric in this view is synthetic.' :
        'GPU FP16 · '+gpuSource+' · '+gpuRows.length+' shape/configuration measurements.';
    el('pipelineNote').textContent = demo ? 'Synthetic workloads use a residual cost model trained on synthetic examples.' :
        'The selector ranks configurations using PyTorch-normalized latencies from up to three other shapes. The sweep supplies held-out latencies for the frozen shortlist. Candidate counts measure trials. Elapsed tuning time was not measured.';
    el('sourceLinks').hidden = demo || imported;
}

function renderCpu() {
    renderNativeCpu();
    const rows = benchmarkData.cpu;
    const baseline = new Map(rows.filter(r => +r.threads === 1).map(r => [shapeKey(r),+r.latency_us]));
    el('cpuDevice').textContent = rows[0].device+' · '+rows[0].repeats+' timed calls per row';
    el('cpuRows').replaceChildren();
    for (const row of rows) {
        const tr = el('cpuRows').insertRow();
        const ratio = baseline.get(shapeKey(row)) / Number(row.latency_us);
        for (const value of [[row.M,row.N,row.K].join(' × '),row.threads,fmt(+row.latency_us),
            Number.isFinite(ratio) ? fmt(ratio)+'×' : 'N/A',Number(row.max_abs_error).toExponential(2)]) {
            tr.insertCell().textContent = value;
        }
    }
}

function renderNativeCpu() {
    const data=benchmarkData.cpuNative;
    el('nativeCpuView').hidden=!data;
    if (!data) return;
    el('nativeCpuHardware').textContent=data.hardware.model+' · '+data.hardware.logical_cpus+' WSL logical CPUs · AVX2/FMA build';
    const select=el('nativeCpuShape');
    if (!select.options.length) {
        data.shapes.forEach((r,i)=>select.add(new Option(r.shape.join(' × ')+' · '+r.split,i)));
        select.onchange=renderNativeCpu;
        el('nativeCpuPolicy').onchange=renderNativeCpu;
        select.value=String(data.shapes.findIndex(r=>r.split==='test'));
    }
    const shape=data.shapes[Number(select.value)];
    el('nativeCpuConfigs').replaceChildren();
    for (const [id,us] of Object.entries(shape.by_config_us).sort((a,b)=>a[1]-b[1])) {
        const match=id.match(/^B(\d+)T(\d+)$/);
        const threads=match?match[2]:id.startsWith('PT')?id.slice(2):1;
        tableRow(el('nativeCpuConfigs'),[id,match?match[1]:'—',threads,fmt(us),fmt(2*shape.shape.reduce((a,b)=>a*b,1)/us/1000),'Passed FP64 check']);
    }
    el('nativeCpuPolicies').replaceChildren();
    for (const r of data.comparisons.filter(r=>r.shape.join(',')===shape.shape.join(',') && r.policy.split('-')[0]===el('nativeCpuPolicy').value)) {
        tableRow(el('nativeCpuPolicies'),[r.trial+' / '+r.policy,r.selected,fmt(r.latency_us),fmt(r.speedup)+'×',r.candidates,fmt(r.tuning_ms)]);
    }
    if (shape.split==='train') tableRow(el('nativeCpuPolicies'),['Training shape: no held-out policy score','—','—','—','—','—']);
}

function latencyBars(target, times) {
    const max = Math.max(times.pytorch, times.kernellab);
    target.replaceChildren();
    for (const [key, label, color] of [['pytorch','PyTorch','var(--blue)'],['kernellab','KernelLab','var(--aqua)']]) {
        const row = document.createElement('div');
        row.className = 'barrow';
        const name = document.createElement('span');
        name.textContent = label;
        const track = document.createElement('div');
        track.className = 'bartrack';
        const fill = document.createElement('div');
        fill.className = 'barfill';
        fill.style.background = color;
        fill.style.width = 100 * times[key] / max + '%';
        track.append(fill);
        const number = document.createElement('span');
        number.className = 'num';
        number.textContent = fmt(times[key]) + ' µs';
        row.append(name, track, number);
        target.append(row);
    }
}

function tableRow(body, cells) {
    const row = body.insertRow();
    for (const cell of cells) row.insertCell().textContent = cell;
}

function renderInference() {
    renderFinalGpu();
    el('repeatedView').hidden = !benchmarkData.repeated;
    if (benchmarkData.repeated) {
        el('repeatedPolicies').replaceChildren();
        for (const r of benchmarkData.repeated.gemm) {
            tableRow(el('repeatedPolicies'),[r.policy,r.policy==='fixed'?1:r.policy==='exhaustive'?12:3,fmt(r.speedup,3)+'×',
                r.ci95.map(v=>fmt(v,3)).join(' – '),fmt(r.tuning_ms[1])]);
        }
    }
    const {mlp, fusion, tuning} = benchmarkData.inference;
    if (!el('mlpBatch').options.length) {
        mlp.cases.forEach((r,i) => el('mlpBatch').add(new Option(String(r.batch),i)));
        tuning.cases.forEach((r,i) => el('liveShape').add(new Option(r.shape.join(' × '),i)));
    }
    const run = mlp.cases[Number(el('mlpBatch').value)];
    latencyBars(el('mlpWallBars'), run.end_to_end_us);
    latencyBars(el('mlpDeviceBars'), run.device_us);
    const speedup = run.end_to_end_us.pytorch / run.end_to_end_us.kernellab;
    const wallWinner = speedup > 1 ? 'KernelLab was faster' : speedup < 1 ? 'PyTorch was faster' : 'The median times were equal';
    el('mlpSummary').textContent = wallWinner+' end to end. PyTorch / KernelLab latency: '+fmt(speedup,3)+'×. '+
        'Selected kernels '+run.layers.map(l => l.selected).join(' → ')+
        '. Two-layer optimization '+fmt(run.optimization_wall_ms/1000)+' s. Maximum absolute output difference '+run.max_abs_error+'.';
    const sweep = tuning.cases[Number(el('liveShape').value)];
    const body = el('liveRows');
    body.replaceChildren();
    for (const name of ['fixed','random','forest','exhaustive']) {
        const r = sweep.strategies.find(s => s.strategy === name);
        tableRow(body,[name,r.selected,r.candidates,fmt(r.tuning_wall_ms/1000),fmt(r.worker_wall_ms/1000),fmt(r.score_us),
            fmt(r.speedup_vs_fixed)+'×',fmt(r.regret_pct,1)+'%']);
    }
    const forest = sweep.strategies.find(r => r.strategy === 'forest');
    const outcome = forest.speedup_vs_fixed > 1 ? 'faster than' : forest.speedup_vs_fixed < 1 ? 'slower than' : 'equal to';
    el('liveSummary').textContent = 'The forest choice was '+outcome+' fixed C04 on independent retiming. '+
        'Best retimed kernel: '+sweep.oracle+' at '+fmt(sweep.score_latencies_us[sweep.oracle])+' µs.';
    const fused = el('fusionRows');
    fused.replaceChildren();
    for (const f of fusion.cases) tableRow(fused,[f.shape.join(' × '),fmt(f.torch_us),fmt(f.unfused_us),
        fmt(f.fused_us),fmt(f.torch_us/f.fused_us)+'×']);
}

function renderFinalGpu() {
    const data=benchmarkData.final;
    if (!data) return;
    const select=el('finalGpuShape');
    if (!select.options.length) {
        for(const key of new Set(data.gpuTrials.map(r=>r.shape.join(','))))select.add(new Option(key.replaceAll(',',' × '),key));
        select.onchange=renderFinalGpu;
        el('finalGpuPolicy').onchange=renderFinalGpu;
    }
    el('finalGpuRows').replaceChildren();
    for(const r of data.gpuTrials.filter(r=>r.shape.join(',')===select.value && r.policy.split('-')[0]===el('finalGpuPolicy').value)) {
        tableRow(el('finalGpuRows'),[r.trial+' / '+r.policy,r.selected,fmt(r.latency_us),
            fmt(2*r.shape.reduce((a,b)=>a*b,1)/r.latency_us/1000),r.candidates,fmt(r.tuning_ms)]);
    }
}

function renderFinalOverview() {
    const data=benchmarkData.final;
    el('finalOverview').hidden=!data || mode==='demo';
    if(!data)return;
    el('finalPolicies').replaceChildren();
    for(const r of data.policies)tableRow(el('finalPolicies'),[
        r.architecture+' '+r.precision+' / '+r.policy,
        fmt(r.speedup,3)+'× ('+r.ci95.map(x=>fmt(x,3)).join('–')+')',
        r.candidates+' / '+r.total,fmt(r.tuning_ms),fmt(r.median_wall_reduction_pct,1)+'%']);
}

function setMode(next) {
    mode = next;
    renderFinalOverview();
    const cpu = mode === 'cpu', demo = mode === 'demo';
    document.body.classList.toggle('demo', demo);
    const inference = mode === 'inference';
    for (const name of ['gpu','cpu','demo','inference']) el(name+'Tab').setAttribute('aria-pressed', String(name === next));
    el('gpuView').hidden = cpu || inference;
    el('inferenceView').hidden = !inference;
    el('cpuView').hidden = !cpu;
    if (inference) {
        el('viewTitle').textContent = 'Inference on the RTX GPU';
        el('viewSubtitle').textContent = benchmarkData.inference.mlp.device+' · FP16 · measured locally';
        el('modePill').textContent = 'MEASURED INFERENCE';
        renderInference();
        return;
    }
    el('viewTitle').textContent = cpu ? 'CPU threading · FP32' : demo ? 'Synthetic GPU demo' : 'GPU kernel measurements';
    el('modePill').textContent = cpu ? 'MEASURED CPU · FP32' : demo ? 'SYNTHETIC DEMO' : 'MEASURED GPU · FP16';
    if (cpu) {
        el('viewSubtitle').textContent = 'Saved C++ / SIMD / OpenMP and PyTorch CPU FP32 measurements.';
        renderCpu();
        return;
    }
    el('resetBtn').hidden = demo || !imported;
    el('precision').disabled = !demo;
    el('precision').value = 'fp16';
    if (demo) el('preset').innerHTML = demoPresets;
    else {
        el('preset').replaceChildren();
        for (const key of new Set(gpuRows.map(shapeKey))) {
            el('preset').add(new Option(key.replaceAll('x',' × '), key.replaceAll('x',',')));
        }
    }
    const dims = el('preset').value.split(',');
    ['m','n','k'].forEach((id,i) => { el(id).value = dims[i]; el(id).readOnly = !demo; });
    render();
}

function exportCsv() {
    if (!state) return;
    const {shape,rows,ranked} = state;
    const source = mode === 'demo' ? 'synthetic' : 'measured';
    const lines = ['M,N,K,precision,config_id,bm,bn,bk,warps,stages,predicted_rank,latency_us,source'];
    for (const r of rows) {
        const rank = ranked.indexOf(r.id);
        lines.push([shape.M,shape.N,shape.K,shape.precision,r.id,r.bm,r.bn,r.bk,r.warps,r.stages,
            rank<0?'':rank+1,r.latency_us,source].join(','));
    }
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([lines.join('\n')], {type:'text/csv'}));
    link.download = 'kernellab_'+shapeKey(shape)+'_'+source+'.csv';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

el('inferenceTab').hidden = !benchmarkData.inference;
for (const name of ['gpu','cpu','demo','inference']) el(name+'Tab').addEventListener('click', () => setMode(name));
for (const id of ['mlpBatch','liveShape']) el(id).addEventListener('change', renderInference);
el('preset').addEventListener('change', () => {
    if (el('preset').value === 'custom') return;
    const values = el('preset').value.split(',');
    ['m','n','k'].forEach((id,i) => el(id).value = values[i]);
    render();
});
for (const id of ['m','n','k']) el(id).addEventListener('change', () => { el('preset').value='custom'; render(); });
for (const id of ['objective','precision']) el(id).addEventListener('change', render);
el('runBtn').addEventListener('click', render);
el('exportBtn').addEventListener('click', exportCsv);
el('resetBtn').addEventListener('click', () => {
    gpuRows = importGpuCsv(benchmarkData.gpuCsv);
    gpuSource = 'measurements.csv';
    imported = false;
    setMode('gpu');
});
el('importFile').addEventListener('change', async event => {
    const file = event.target.files[0];
    if (!file) return;
    try {
        gpuRows = importGpuCsv(await file.text());
        gpuSource = file.name;
        imported = true;
        setMode('gpu');
    } catch (error) { el('notice').textContent = error.message; }
    event.target.value = '';
});
setMode('gpu');

const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(__dirname+'/index.html','utf8');
function element(){return {value:'',textContent:'',className:'',hidden:false,dataset:{},append(){},replaceChildren(){},setAttribute(){},addEventListener(){},getContext(){return {};},clientWidth:0,clientHeight:0};}
const els={};
const context=vm.createContext({document:{getElementById:id=>els[id]??=(element()),createElement:element},window:{devicePixelRatio:1},console});
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
const run=code=>vm.runInContext(code,context);

// --- splitCSVLine: quoted fields, embedded commas, escaped quotes ---
assert.equal(run('JSON.stringify(splitCSVLine(\'"5","21","0","A1"\'))'),'["5","21","0","A1"]');
assert.equal(run('JSON.stringify(splitCSVLine(\'a,b,c\'))'),'["a","b","c"]');
assert.equal(run('JSON.stringify(splitCSVLine(\'"a, b","c""d"\'))'),'["a, b","c\\"d"]');

// --- parseSpikesCSV: real MCS spikes.csv shape (BOM, quoted string
// columns, unquoted numeric Timestamp, \r\n line endings) ---
const BOM='﻿';
const header='"Channel ID","Channel Label","Well ID","Well Label","Compound ID","Compound Name","Experiment","Dose [pM]","Dose Label","Timestamp [µs]","Maximum Amplitude [pV]","Minimum Amplitude [pV]","Peak-to-peak Amplitude [pV]"';
const rows=[
  '"21","21","0","A1","No Group","No Group","exp","0","Control",0,1,-1,2',
  '"21","21","0","A1","No Group","No Group","exp","0","Control",100000,1,-1,2',
  '"21","21","0","A1","No Group","No Group","exp","0","Control",400000,1,-1,2',
  '"11","11","0","A1","No Group","No Group","exp","0","Control",50000,1,-1,2',
  '"11","11","0","A1","No Group","No Group","exp","0","Control",450000,1,-1,2',
  '"5","5","1","A2","No Group","No Group","exp","0","Control",0,1,-1,2',
];
const csv=BOM+[header,...rows].join('\r\n')+'\r\n';
run(`var wells=parseSpikesCSV(${JSON.stringify(csv)})`);
assert.equal(run('wells.size'),2);
assert.equal(run("wells.get('A1').get('21').length"),3);
assert.equal(run("wells.get('A1').get('11').length"),2);
assert.ok(Math.abs(run("wells.get('A1').get('21')[1]")-0.1)<1e-9); // µs -> s
assert.equal(run("wells.get('A2').get('5').length"),1);

assert.throws(()=>run('parseSpikesCSV("")'),/Empty file/);
assert.throws(()=>run('parseSpikesCSV("a,b,c\\n1,2,3")'),/Missing Well Label/);

// --- wellChannelOrder: numeric channel ids sort numerically, not lexically ---
assert.equal(run("JSON.stringify(wellChannelOrder(wells.get('A1')))"),'["11","21"]');

// --- wellPanelData: duration, per-channel-normalised rate ---
run('var panel=wellPanelData(wells.get("A1"), 0.5)');
assert.ok(Math.abs(run('panel.duration')-0.45)<1e-9);
assert.equal(run('panel.n'),2);
assert.equal(run('panel.nBins'),1);
assert.equal(run('panel.rate[0]'),5/0.5/2); // 5 spikes total, 1 bin, 2 channels
assert.equal(run('panel.maxRate'),5/0.5/2);

// --- wellPanelData maxFr: channel '21' (3 spikes / 0.45s ≈ 6.7Hz) exceeds
// maxFr=5, so it's dropped; only channel '11' (2 spikes) remains ---
run('var filtered=wellPanelData(wells.get("A1"), 0.5, 5)');
assert.equal(run('JSON.stringify(filtered.order)'),'["11"]');
assert.equal(run('filtered.n'),1);
assert.ok(Math.abs(run('filtered.duration')-0.45)<1e-9); // last spike of channel '11'
assert.equal(run('filtered.rate[0]'),2/0.5/1);

// --- maxFr so strict every channel is dropped -> n=0, no division by zero ---
run('var none=wellPanelData(wells.get("A1"), 0.5, 0)');
assert.equal(run('none.n'),0);
assert.equal(run('none.order.length'),0);
assert.ok(Number.isFinite(run('none.maxRate')));

// --- maxFr=null behaves exactly like the unfiltered call above ---
run('var unfiltered=wellPanelData(wells.get("A1"), 0.5, null)');
assert.equal(run('JSON.stringify(unfiltered.order)'),'["11","21"]');

console.log('Passed: CSV line quoting, BOM/quoted-column parsing, channel ordering, per-well rate/duration, max-FR filtering.');

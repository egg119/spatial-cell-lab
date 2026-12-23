// 在源码目录运行 node verify.js 即可复算。仅依赖 Node 内置模块。
const A=require('./analysis.js'),fs=require('node:fs'),assert=require('node:assert/strict');
const original=A.simulate(), {tagged}=A.cluster(original);
assert.deepEqual(A.parseCSV(fs.readFileSync(__dirname+'/cells.csv','utf8'),1200,800),original);
const boxes=A.boxes();
const rows=['roi,radius_um,total,nP,nQ,area_mm2,density_per_mm2,median_um,hits,rate'];
const links=['roi,source_id,target_id,distance_um'];
for(const [i,roi] of boxes.entries()) {
  for(const [j,r] of [5,10,15,20].entries()){
    const m=A.measure(tagged,roi,.5,r);
    assert.equal(m.count,200); assert.equal(m.area,0.04); assert.equal(m.density,5000);
    assert.equal(m.sourceCount,110);assert.equal(m.targetCount,90);
    assert.equal(m.hits,[[26,97,106,108],[20,60,87,103]][i][j]);
    const name='AB'[i];
    rows.push([name,r,m.count,m.sourceCount,m.targetCount,m.area,m.density,m.median,m.hits,m.rate].join(','));
    if(r===10)for(const t of m.pairs)links.push([name,t.a.id,t.b.id,t.d].join(','));
  }
}
const points=[{x:0,y:0,group:'P'},{x:3,y:4,group:'Q'},{x:6,y:5,group:'Q'}];
const roi={x:0,y:0,w:6,h:6}, check=A.measure(points,roi,1,5);
assert.equal(check.count,2);assert.equal(check.median,5);assert.equal(check.hits,1);
assert.equal(A.measure(points,roi,2,5).median,10);assert.equal(A.measure(points,roi,2,5).area,4*check.area);
assert.equal(A.measure(points.slice(0,1),roi,1,5).median,null);
assert.equal(A.measure([],roi,1,5).rate,null);
assert.throws(()=>A.parseCSV('id,x,y,p,q\n1,0,0,1,2\n1,2,3,4,5',10,10));
assert.throws(()=>A.cluster([{p:2,q:2},{p:2,q:2}]));
const replicate=['seed,rate_A,rate_B,difference'];
for(let seed=1226;seed<=1255;seed++){
  const g=A.cluster(A.simulate(seed)).tagged;
  const [a,b]=boxes.map(q=>A.measure(g,q,.5,10).rate);
  replicate.push([seed,a,b,a-b].join(','));
}
function record(name,lines){
  const path=__dirname+'/'+name, data=lines.join('\n')+'\n';
  if(process.argv.includes('--write'))fs.writeFileSync(path,data);
  else {
    const old=fs.readFileSync(path,'utf8').trim().split(/\r?\n/);
    assert.equal(old.length,lines.length);
    lines.forEach((l,i)=>l.split(',').forEach((x,j)=>{
      const y=old[i].split(',')[j];assert.ok(x===y||Math.abs(+x- +y)<1e-9);
    }));
  }
}
record('summary.csv',rows);record('pairs.csv',links);record('repeats.csv',replicate);
console.log(rows.join('\n'));
console.log('PASS: ROI, groups, scale, boundaries, empty sets, input validation, 220 pairs and 30 repetitions.');

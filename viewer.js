'use strict';
const $=id=>document.getElementById(id),canvas=$('view'),ctx=canvas.getContext('2d');
let W=1200,H=800,cells,rects,clusters,base,stats,mode=4,scale=.5,radius=10,tool=-1,drag=null;
let zoom=1,panX=0,panY=0,sim=true;
const colors=['#ffe781','#cfb4ff'],C={P:'#35eed0',Q:'#ff9374'};
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
// 合成双通道荧光视野。按每个对象的坐标与强度生成显示层；计算始终读点表。
function renderField(points){
  const b=document.createElement('canvas'); b.width=W;b.height=H;
  const g=b.getContext('2d'),rand=Analysis.random(522),im=g.createImageData(W,H);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const k=4*(x+y*W),n=rand()*8+3*Math.sin(x/48+Math.cos(y/24))+3*Math.sin(y/43+Math.cos(x/37));
    im.data[k]=4+n*.5;im.data[k+1]=12+n;im.data[k+2]=30+n*1.4;im.data[k+3]=255;
  }
  g.putImageData(im,0,0);g.globalCompositeOperation='lighter';
  for(const c of points){
    const t=c.p/(c.p+c.q),r=5+rand()*4,a=rand()*Math.PI;
    const color=[Math.round(234-195*t),Math.round(45+156*t),Math.round(41+99*t)].join(',');
    g.save();g.translate(c.x,c.y);g.rotate(a);g.scale(1.18,.69+rand()*.36);
    const grad=g.createRadialGradient(0,0,0,0,0,r*2.1);
    for(const [k,o] of [[0,.22],[.29,.32],[.4,.7],[.49,.39],[.68,.15],[1,0]])grad.addColorStop(k,'rgba('+color+','+o+')');
    g.fillStyle=grad;g.fillRect(-3*r,-3*r,6*r,6*r);
    for(let i=0;i<95;i++){
      const a=rand()*Math.PI*2,d=Math.sqrt(rand())*r*1.25;
      g.fillStyle=d<r*.5?'rgba(70,95,250,.3)':'rgba('+color+',.24)';
      g.fillRect(Math.sin(a)*d,Math.cos(a)*d,1.2,1.2);
    }
    g.restore();
  }
  return b;
}
function start(newCells,image,w,h,isDemo){
  const result=Analysis.cluster(newCells);
  W=w;H=h;cells=newCells;clusters=result.tagged;sim=isDemo;
  base=sim?renderField(cells):image;rects=Analysis.boxes(W,H);
  $('badge').textContent=(sim?'模拟视野':'本地点表')+'　仅供教学';
  tool=-1;drag=null;zoom=1;panX=panY=0;update();
}
const fixed=(v,n=2)=>v==null?'无数据':v.toFixed(n);
const pct=x=>x==null?'无来源':fixed(100*x,1)+'%';
function update(){
  stats=rects.map(r=>Analysis.measure(clusters,r,scale,radius,$('direction').value));
  const rows=[['面积 (mm²)',m=>+m.area.toPrecision(4)],['对象数',m=>m.count],['密度 (个/mm²)',m=>Math.round(m.density)],
    ['来源数 / 目标数',m=>m.sourceCount+' / '+m.targetCount],['距离中位数 (µm)',m=>fixed(m.median)],
    ['半径内命中数',m=>m.hits],['命中比例',m=>pct(m.rate)]];
  $('metrics').innerHTML=rows.map(([k,f])=>'<tr><td>'+k+'</td>'+stats.map(m=>'<td>'+f(m)+'</td>').join('')+'</tr>').join('');
  $('diff').textContent=stats.every(m=>m.rate!=null)?'A 减 B 为 '+fixed(100*(stats[0].rate-stats[1].rate),1)+' 个百分点':'来源为空，无法比较';
  const a=$('direction').value,b=a==='Q'?'P':'Q';
  $('desc').textContent='各区独立计算。每个 '+a+' 点在 '+radius+' µm 内有至少一个 '+b+' 点就计为命中。分母是区内全部 '+a+' 点。';
  $('info').textContent=W+' × '+H+' px　'+cells.length+' 个对象';
  $('key').textContent=[
    sim?'模拟双通道图像。青绿与橙红代表两路不同信号。':'原始视野。未导入图像时只显示点位。',
    '黄色框为 A，紫色框为 B。按点中心统计，包含左、上边界。',
    '蛋白 P 表达量从低到高依次为深蓝、紫红、亮黄。色阶范围为本图最小值到最大值。',
    'K-means 分为两簇。青绿为 P 簇，橙红为 Q 簇。位置不参与聚类。',
    '青绿为 P 簇，橙红为 Q 簇。实线连接半径内最近目标，白圈标出未命中的来源点。'
  ][mode];
  for(const el of $('radii').children)el.classList.toggle('on',parseInt(el.textContent)===radius);
  for(const el of document.querySelectorAll('[data-v]'))el.classList.toggle('on',+el.dataset.v===mode);
  for(const [i,id] of ['drawA','drawB'].entries())$(id).classList.toggle('on',i===tool);
  canvas.style.cursor=tool<0?'grab':'crosshair';
  $('tip').textContent=tool<0?'点击重画后，在图中按住左键拉出矩形。按 Esc 取消。':'请拖动选取区域 '+ 'AB'[tool]+'。按 Esc 取消。';
  draw();
}
function camera(){
 const s=Math.min(1440/W,960/H)*zoom;
 return [s,720-W*s/2+panX,480-H*s/2+panY];
}
function draw(){
 const g=ctx,[s,x,y]=camera();
 g.fillStyle='#071427';g.fillRect(0,0,1440,960);g.save();g.setTransform(s,0,0,s,x,y);
 if(base){g.globalAlpha=mode<2?1:mode===2?.1:.24;g.drawImage(base,0,0);g.globalAlpha=1;}
 g.lineWidth=2/s;
 if(mode===4)for(const m of stats)for(const {a,b,d} of m.pairs){
   g.strokeStyle='#e5faff';g.beginPath();
   if(b&&d<=radius){g.moveTo(a.x,a.y);g.lineTo(b.x,b.y);}
   else g.arc(a.x,a.y,10/s,0,Math.PI*2);
   g.stroke();
 }
 const lo=Math.min(...cells.map(c=>c.p)),hi=Math.max(...cells.map(c=>c.p));
 if(mode>=2||!base)for(const c of clusters){
    const z=(c.p-lo)/(hi-lo||1);
    g.fillStyle=mode===2?'rgb('+Math.round(60+195*Math.min(1,z*1.4))+','+Math.round(40+185*z*z)+','+Math.round(160-110*z)+')':mode<2?'#e2e9fd':C[c.group];
    g.beginPath();g.arc(c.x,c.y,(mode===2?7:5.2)/s,0,Math.PI*2);g.fill();
 }
 if(mode!==0)rects.forEach((r,i)=>{
    g.lineWidth=3/s;g.strokeStyle=colors[i];g.strokeRect(r.x,r.y,r.w,r.h);
    const yy=r.y*s>50?r.y-47/s:r.y+4/s;
    g.fillStyle=colors[i];g.fillRect(r.x,yy,53/s,44/s);g.fillStyle='#08152b';g.font='bold '+30/s+'px Arial';g.fillText('AB'[i],r.x+16/s,yy+33/s);
 });
 if(drag&&tool>=0&&drag.end){g.strokeStyle='white';g.strokeRect(drag.start.x,drag.start.y,drag.end.x-drag.start.x,drag.end.y-drag.start.y);}
 g.restore();
 const bar=10**Math.floor(Math.log10(300*scale/s)),length=bar*s/scale;
 g.fillStyle='#08152bcc';g.fillRect(19,888,length+160,55);
 g.fillStyle='white';g.fillRect(31,915,length,4);g.font='24px Arial';g.fillText(+bar.toPrecision(3)+' µm',44+length,925);
}
function loc(e){
  const r=canvas.getBoundingClientRect(),u=(e.clientX-r.left)*1440/r.width,v=(e.clientY-r.top)*960/r.height,[s,x,y]=camera();
  return {u,v,x:clamp((u-x)/s,0,W),y:clamp((v-y)/s,0,H)};
}
canvas.onwheel=e=>{
 e.preventDefault();const p=loc(e);zoom=clamp(zoom*(e.deltaY<0?1.25:.8),1,12);
 const [s]=camera();panX=zoom===1?0:p.u-720+(W/2-p.x)*s;panY=zoom===1?0:p.v-480+(H/2-p.y)*s;draw();
};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={start:loc(e),panX,panY};};
canvas.onpointermove=e=>{
 const p=loc(e);$('position').textContent='X '+fixed(p.x*scale,1)+'　Y '+fixed(p.y*scale,1)+' µm　'+fixed(zoom,2)+'×';
 if(!drag)return;drag.end=p;
 if(tool<0){panX=drag.panX+p.u-drag.start.u;panY=drag.panY+p.v-drag.start.v;}
 draw();
};
canvas.onpointerup=e=>{
 if(!drag)return;
 const a=drag.start,b=loc(e),w=Math.abs(a.x-b.x),h=Math.abs(a.y-b.y);
 if(tool>=0&&w>=1&&h>=1){rects[tool]={x:Math.min(a.x,b.x),y:Math.min(a.y,b.y),w,h};tool=-1;}
 drag=null;update();
};
canvas.onpointercancel=()=>{drag=null;draw();};
document.onkeydown=e=>{if(e.key==='Escape'){drag=null;tool=-1;update();}};
for(const e of document.querySelectorAll('[data-v]'))e.onclick=()=>{tool=-1;mode=+e.dataset.v;update();};
for(const e of $('radii').children)e.onclick=()=>{radius=parseInt(e.textContent);mode=4;update();};
for(const [i,id] of ['drawA','drawB'].entries())$(id).onclick=()=>{tool=i;if(!mode)mode=1;update();};
$('scale').onchange=()=>{if($('scale').checkValidity()&&+$('scale').value>0)scale=+$('scale').value;$('scale').value=scale;update();};
$('direction').onchange=()=>{mode=4;update();};
$('boxes').onclick=()=>{rects=Analysis.boxes(W,H);tool=-1;update();};
$('home').onclick=()=>{zoom=1;panX=panY=0;draw();};
$('reset').onclick=()=>location.reload();
for(const key of ['photo','file'])$(key).onchange=()=>$('message').textContent=['photo','file'].map(k=>$(k).files[0]?.name).filter(Boolean).join('，');
$('apply').onclick=async()=>{
 try{
   const f=$('file').files[0],img=$('photo').files[0];
   if(!f||f.size>2000000)throw Error('请选择小于 2 MB 的 CSV 文件');
   const bg=img?await createImageBitmap(img):null,w=bg?.width||1200,h=bg?.height||800;
   if(w*h>16000000)throw Error('请选用不超过 1600 万像素的局部视野');
   start(Analysis.parseCSV(await f.text(),w,h),bg,w,h,false);
   $('message').textContent='已载入，请确认坐标标定。';
 }catch(e){$('message').textContent=e.message;}
};
function download(name,data,type){
 const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([data],{type}));link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000);
}
$('save').onclick=()=>download('results.json',JSON.stringify({sim,W,H,scale,radius,source:$('direction').value,rects,stats,clusters},null,2),'application/json');
$('pairs').onclick=()=>download('links.csv',['roi,source_group,source_id,target_id,distance_um,radius_um,hit',...stats.flatMap((m,i)=>m.pairs.map(t=>['AB'[i],t.a.group,t.a.id,t.b?.id,t.d,radius,+(!!t.b&&t.d<=radius)].join(',')))].join('\n'),'text/csv');
start(Analysis.simulate(),null,1200,800,true);

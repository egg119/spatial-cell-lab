// 课程版：校准系数为 µm/px，ROI 以原始像素表示，左右区域独立统计。
const Analysis = (() => {
  function random(seed) {
    return () => { seed=(Math.imul(seed,1664525)+1013904223)>>>0; return seed/4294967296; };
  }
  function simulate(seed=1225) {
    const r=random(seed), cells=[];
    const noise=()=>r()+r()+r()-1.5;
    // 左右各有110个来源点和90个目标点。A中前70个目标点靠近来源点，B的目标点独立抽样。
    for (const left of [100,700]) {
      let points=[];
      function add(x,y,p) {
        const fix=n=>+n.toFixed(3);
        cells.push({id:cells.length+1,x:fix(x),y:fix(y),
          p:fix(Math.max(1,(p?79:25)+noise()*23)),q:fix(Math.max(1,(p?22:76)+noise()*23))});
      }
      for(let i=0;i<110;i++){
        const x=left+20+r()*360,y=220+r()*360;
        points.push([x,y]); add(x,y,true);
      }
      for(let i=0;i<90;i++){
        if(left===100 && i<70){
          const a=r()*Math.PI*2,d=7+r()*12;
          add(points[i][0]+d*Math.cos(a),points[i][1]+d*Math.sin(a),false);
        }else add(left+20+r()*360,220+r()*360,false);
      }
    }
    while(cells.length<720){
      const x=12+1176*r(),y=12+776*r();
      if(y>=200&&y<=600&&((x>=100&&x<=500)||(x>=700&&x<=1100)))continue;
      add(x,y,r()<0.5);
    }
    return cells;
  }
  function parseCSV(txt,w,h){
    const [head,...lines]=txt.trim().split(/\r?\n/);
    if(head.trim()!=='id,x,y,p,q'||lines.length<2||lines.length>5000)throw Error('需要 2 至 5000 行，表头为 id,x,y,p,q');
    const ids=new Set();
    return lines.map((line,i)=>{
      const fields=line.split(',');
      const [id,x,y,p,q]=fields.map(Number);
      if(fields.length!==5||fields.some(u=>!u.trim()||!Number.isFinite(+u))||
        !Number.isSafeInteger(id)||id<1||ids.has(id)||x<0||x>=w||y<0||y>=h||Math.max(Math.abs(p),Math.abs(q))>1e9)
        throw Error('第 '+(i+2)+' 行编号、列数、强度或坐标异常');
      ids.add(id);return {id,x,y,p,q};
    });
  }
  // 标准化后在二维表达空间聚类。固定极值初始化使复算不依赖运行平台的随机种子。
  function cluster(cells){
    const mean=a=>a.reduce((u,v)=>u+v,0)/a.length;
    const z=['p','q'].map(k=>{
      const m=mean(cells.map(c=>c[k])),s=Math.sqrt(mean(cells.map(c=>(c[k]-m)**2)))||1;
      return cells.map(c=>(c[k]-m)/s);
    });
    const v=cells.map((_,i)=>[z[0][i],z[1][i]]);
    const dist=(x,y)=>(x[0]-y[0])**2+(x[1]-y[1])**2;
    const far=a=>v.reduce((b,x)=>dist(x,a)>dist(b,a)?x:b);
    let a=far([0,0]),b=far(a);
    if(!dist(a,b))throw Error('所有表达向量相同，无法分成两簇');
    let labels=[],iter=0;
    for(;iter<100;iter++){
      const next=v.map(x=>+(dist(x,a)>dist(x,b)));
      if(next.every((l,i)=>l===labels[i]))break;
      labels=next;
      [a,b]=[0,1].map(j=>z.map(axis=>mean(axis.filter((_,i)=>labels[i]===j))));
    }
    const tagged=cells.map((c,i)=>({...c,group:labels[i]===+(a[0]<b[0])?'P':'Q'}));
    return {tagged,iter};
  }
  const contains=(r,c)=>c.x>=r.x&&c.x<r.x+r.w&&c.y>=r.y&&c.y<r.y+r.h;
  function measure(tagged,r,scale,radius,source='P'){
    const inside=tagged.filter(c=>contains(r,c)),src=inside.filter(c=>c.group===source),
      dst=inside.filter(c=>c.group!==source),area=r.w*r.h*scale**2/1e6;
    const pairs=src.map(a=>{
      let b=null,d=Infinity;
      for(const c of dst){
        const t=Math.hypot(a.x-c.x,a.y-c.y)*scale;
        if(t<d){d=t;b=c;}
      }
      return {a,b,d:b?d:null};
    });
    const ds=pairs.filter(e=>e.b).map(e=>e.d).sort((a,b)=>a-b),n=ds.length;
    const hits=ds.filter(d=>d<=radius).length;
    return {count:inside.length,area,density:inside.length/area,sourceCount:src.length,
      targetCount:dst.length,hits,rate:src.length?hits/src.length:null,
      median:n?(ds[Math.floor((n-1)/2)]+ds[Math.floor(n/2)])/2:null,pairs};
  }
  function boxes(w=1200,h=800){
    return [1,7].map(i=>({x:w*i/12,y:h/4,w:w/3,h:h/2}));
  }
  const csv=cells=>'id,x,y,p,q\n'+cells.map(c=>[c.id,c.x,c.y,c.p,c.q].join(',')).join('\n');
  return {simulate,parseCSV,cluster,measure,boxes,random,csv,contains};
})();
if(typeof module!=='undefined')module.exports=Analysis;

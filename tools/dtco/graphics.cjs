'use strict';
module.exports = function graphics() {
  const palette={blue:'#104881',orange:'#b34b00',red:'#ad1746',violet:'#725094',ink:'#172f45',muted:'#475f73',grid:'#dbe4ea',paper:'#fff'};
  const {ink,muted,grid,blue}=palette;
  const esc=s=>String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
  const round=x=>+Number(x).toFixed(3);
  const pts=list=>list.map(p=>p.map(round).join(',')).join(' ');
  const stroke=(c,w,d)=>' stroke="'+c+'" stroke-width="'+w+'"'+(d?' stroke-dasharray="'+d+'"':'');
  const svg=(h,body)=>'<svg xmlns="http://www.w3.org/2000/svg" width="560" height="'+h+'" viewBox="0 0 560 '+h+'" font-family="Arial, Helvetica, sans-serif"><rect width="560" height="'+h+'" fill="#fff"/>'+body+'</svg>';
  const text=(x,y,t,size=18,c=ink,anchor='middle',weight=500)=>'<text x="'+round(x)+'" y="'+round(y)+'" fill="'+c+'" text-anchor="'+anchor+'" font-size="'+size+'" font-weight="'+weight+'">'+esc(t)+'</text>';
  const line=(a,b,c,d,col=ink,w=2,dash='')=>'<line x1="'+round(a)+'" y1="'+round(b)+'" x2="'+round(c)+'" y2="'+round(d)+'"'+stroke(col,w,dash)+'/>';
  const rect=(x,y,w,h,fill='none',col=ink,r=0,sw=1.6)=>'<rect x="'+round(x)+'" y="'+round(y)+'" width="'+round(w)+'" height="'+round(h)+'" rx="'+r+'" fill="'+fill+'"'+stroke(col,sw)+'/>';
  const circle=(x,y,r,fill=ink,col='none',w=1.5)=>'<circle cx="'+round(x)+'" cy="'+round(y)+'" r="'+r+'" fill="'+fill+'"'+stroke(col,w)+'/>';
  const path=(d,col=ink,w=2,fill='none',dash='')=>'<path d="'+d+'" fill="'+fill+'" stroke-linejoin="round"'+stroke(col,w,dash)+'/>';
  const poly=(p,c=blue,w=3,dash='')=>p.length?'<polyline points="'+pts(p)+'" fill="none" stroke-linejoin="round"'+stroke(c,w,dash)+'/>':'';
  const arrow=(a,b,c,d,col=ink,w=2,dash='')=>{
    const theta=Math.atan2(d-b,c-a), u=Math.cos(theta),v=Math.sin(theta);
    const h=Math.min(8+w,Math.hypot(c-a,d-b)*.42),x=c-u*h,y=d-v*h;
    return line(a,b,x+u*h*.25,y+v*h*.25,col,w,dash)+'<polygon points="'+pts([[c,d],[x-v*h*.45,y+u*h*.45],[x+v*h*.45,y-u*h*.45]])+'" fill="'+col+'"/>';
  };
  const curve=(lo,hi,fn,n=120)=>Array.from({length:n+1},(_,i)=>{const x=lo+(hi-lo)*i/n;return [x,fn(x)];});
  const fmt=n=>+Number(n).toPrecision(4)+'';
  function ticks([a,b]) {
    const desired=(b-a)/4, pow=10**Math.floor(Math.log10(desired));
    const step=pow*[1,2,2.5,5,10].find(v=>v*pow>=desired*.95);
    const out=[];
    for(let j=Math.ceil(a/step-1e-9);j<=Math.floor(b/step+1e-9);j++)out.push(+((j*step).toPrecision(7)));
    return out;
  }
  function plot({x,y,xlabel='',ylabel='',series,dots=[],xticks=ticks(x),yticks=ticks(y),height=340,annotate,mapY=v=>v}) {
    const left=Math.max(60,Math.max(...yticks.map(n=>fmt(n).length))*12+16),right=534,top=43;
    const names=series.filter(s=>s.name), cols=names.some(s=>s.name.length>21)?1:2, rows=Math.ceil(names.length/cols);
    const H=Math.max(height,257+rows*28), bottom=H-76-30*rows;
    // Domain endpoints are tick locations, not clip edges. Keep complete rail
    // strokes and even the largest hollow marker inside the frame on all sides.
    const pad=13;
    const X=a=>left+pad+(a-x[0])*(right-left-2*pad)/(x[1]-x[0]);
    // Tick values and samples are always supplied in physical units.
    const floor=mapY(y[0]),span=mapY(y[1])-floor;
    const Y=b=>bottom-pad-(mapY(b)-floor)*(bottom-top-2*pad)/span;
    let b=text(15,28,ylabel,22,ink,'start',600);
    for (const n of xticks) b+=line(X(n),top,X(n),bottom,grid,1)+text(X(n),bottom+31,fmt(n),21,muted);
    for (const n of yticks) b+=line(left,Y(n),right,Y(n),n===0?'#a4b6c3':grid,1)+text(left-10,Y(n)+7,fmt(n),21,muted,'end');
    b+=line(left,top,left,bottom,muted,1.35)+line(left,bottom,right,bottom,muted,1.35)+text((left+right)/2,bottom+58,xlabel,22);
    // Area fills stop at the zero tick. Closed bands have their own baseline.
    let marks='',samples='';
    const inside=(u,v)=>u>=x[0]&&u<=x[1]&&v>=y[0]&&v<=y[1];
    for (const s of series) {
      const p=s.points.map(([a,b])=>[X(a),Y(b)]);
      if(s.shade && p.length) marks+='<polygon points="'+pts(s.closed?p:[[p[0][0],Y(0)],...p,[p.at(-1)[0],Y(0)]])+'" fill="'+s.shade+'"/>';
      marks+=poly(p,s.color||blue,s.width??3,s.dash);
      if(s.dots) for(const [u,v] of s.points)if(inside(u,v))samples+=circle(X(u),Y(v),4,s.color||blue);
    }
    b+='<svg x="'+left+'" y="'+top+'" width="'+(right-left)+'" height="'+(bottom-top)+'" viewBox="'+[left,top,right-left,bottom-top].join(' ')+'" overflow="hidden">'+marks+'</svg>';
    b+=samples;
    for(const p of dots)if(inside(p.x,p.y))b+=p.ring
      ?circle(X(p.x),Y(p.y),p.r??8,'none',p.color||blue,2.8)
      :circle(X(p.x),Y(p.y),p.r??5,p.color||blue,'#fff',1.4);
    names.forEach((s,i)=>{
      const a=cols===1?55:18+i%2*270, t=bottom+86+30*Math.floor(i/cols);
      b+=(s.markerOnly?circle(a+13,t-6,6,s.color):line(a,t-6,a+26,t-6,s.color||blue,3,s.dash))+text(a+33,t,s.name,21,s.color||blue,'start',600);
    });
    return svg(H,b+(annotate?annotate(X,Y,bottom):''));
  }
  // Only this supplementary scale magnifies the neighborhood of a tie.
  // Its limits are fixed for the experiment, and ticks use the physical units.
  function difference({label,value,unit,span,digits=3,negative,positive,reference,gain=200}) {
    const norm=v=>Math.asinh(gain*v/span)/Math.asinh(gain);
    const X=v=>280+224*Math.max(-1,Math.min(1,norm(v)));
    const clean=v=>Math.abs(v)<1e-10?0:v;
    const signed=v=>v===0?'0':(v<0?'−':'+')+fmt(Math.abs(v));
    const display=v=>{
      const a=Math.abs(v);
      return (v<0?'−':v>0?'+':'')+(a&&a<10**-digits?a.toPrecision(2):a.toFixed(digits))+' '+unit;
    };
    const paired=reference!=null, y=paired?110:67;
    value=clean(value);
    const color=value===0?ink:value<0?blue:palette.orange;
    const ticks=[-span,-span/20,0,span/20,span];
    let b=text(16,29,label,22,ink,'start',650)+text(544,29,display(value),22,color,'end',650);
    if(paired)b+=circle(27,57,7,'none',muted,3)+text(45,64,'1 kΩ: '+display(clean(reference)),21,muted,'start')
      +circle(370,57,7,color)+text(386,64,'Selected',21,ink,'start');
    const upper=paired?85:y;
    for(const v of ticks){
      b+=line(X(v),upper-14,X(v),y+12,v===0?ink:grid,v===0?2:1.5)
        +text(X(v),y+35,signed(v),21,muted);
    }
    b+=line(56,y,504,y,grid,4);
    if(paired)b+=line(56,upper,504,upper,grid,3)+circle(X(clean(reference)),upper,7,'#fff',muted,3);
    b+=line(280,y,X(value),y,color,5)+circle(X(value),y,8,color,'#fff',1.5);
    if(Math.abs(value)>span)b+=arrow(X(value),y,X(value)+Math.sign(value)*28,y,color,3);
    b+=text(16,y+69,negative,21,blue,'start',600)+text(544,y+69,positive,21,palette.orange,'end',600)
      +text(280,y+99,'Nonlinear scale, expanded near zero',20,muted);
    return svg(y+114,b);
  }
  // Encode a logic level rather than the identity of an entire signal.
  const logic=(pts,low)=>pts.slice(1).map(([x,y],j)=>{
    const [u,v]=pts[j];
    return v===y?line(u,v,x,y,y===low?blue:palette.orange,3.7):line(u,v,x,y,muted,2);
  }).join('');
  return {svg,plot,difference,line,arrow,rect,circle,path,text,curve,poly,logic,palette};
};

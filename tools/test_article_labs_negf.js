'use strict';
const assert = require('node:assert/strict');
const {level,psi,ldos,contact,windowCurrent} = require('../assets/js/article-labs-negf.js');
const data = require('../assets/code/negf-window.json');
const core = require('../assets/js/negf-core.js');
const near = (a,b,eps=1e-10) => assert(Math.abs(a-b)<eps, a+' vs '+b);

// Direct site-space eigenproblem, including the two Dirichlet end conditions.
for (let N=5;N<=17;N++) for (let n=1;n<=N;n++) {
  let norm=0;
  for (let j=1;j<=N;j++) {
    const u=psi(N,n,j);
    near(2*u-psi(N,n,j-1)-psi(N,n,j+1),level(N,n)*u);
    norm+=u*u;
  }
  near(norm,1);
  near(psi(N,n,N+1),0);
}
near(psi(9,2,5),0);
assert(ldos(4,.04,.382)>10*ldos(5,.04,.382));
for (let j=1;j<=9;j++) for (let k=2;k<=16;k++) {
  for (let i=0;i<=400;i++) {
    const rho=ldos(j,k/100,i/100);
    assert(rho>=0 && rho<3.5);
    near(rho,ldos(10-j,k/100,i/100));
  }
}
for (let i=30;i<=80;i++) {
  const r=i/100;
  let sum=0;
  for(let ix=0;ix<=4000;ix++){
    const E=ix/1000, {shift,gamma,rho}=contact(r,E);
    const sigma=core.leadSelfEnergy(E*core.constants.hoppingEV);
    near(shift,r*r*sigma.real/core.constants.hoppingEV);
    near(gamma,r*r*sigma.gamma/core.constants.hoppingEV);
    assert(rho>=0 && rho<4.1);
    sum+=rho/1000;
  }
  near(sum,1,2e-5);
}
const profile=core.profile();
for(const [E,T,w] of data.quadrature) {
  assert(w>0);
  near(T,core.transmission(E/1000,profile),2e-8);
}
const amp=(l,r,k)=>windowCurrent(data,l,r,k).current;
for(const k of [1,5,8]){
  near(amp(30,30,k),0);
  near(amp(60,-60,k),-amp(-60,60,k));
  assert(amp(60,-60,k)>amp(-15,-60,k));
}
near(amp(60,-60,5),263.09142206,1e-5);
near(data.reference,amp(60,-60,5),1e-5);
for (const row of data.cases) {
  const first=1e-7,last=data.center+150,step=(last-first)/(row.count-1);
  let value=0;
  for(let i=0;i<row.count;i++){
    const x=first+i*step;
    const f=mu=>1/(1+Math.exp((x-data.center-mu)/5));
    value+=step*data.scale*core.transmission(x/1000,profile)*(f(60)-f(-60))*(i===0||i===row.count-1 ? .5 : 1);
  }
  near(value,row.current,1e-5);
  assert(row.spread<1e-12);
}
console.log('NEGF: closed modes, LDOS, self-energy, spectral sum, reservoir current and grid comparisons passed.');

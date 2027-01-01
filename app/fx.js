// Film look: HDR image -> ambient shadowing + light shafts (half size) -> bloom -> haze, tone curve, colour grade -> edge smoothing.
import * as THREE from 'three';
const VS='out vec2 uv0;void main(){uv0=uv;gl_Position=vec4(position.xy,0.,1.);}',H='precision highp float;precision highp sampler2D;precision highp sampler2DShadow;in vec2 uv0;out vec4 o;\n';
const VIEW=`uniform sampler2D tD;uniform vec2 uS;uniform vec2 uT;uniform vec2 uZ;uniform mat3 uR;uniform vec3 uC;
float rawZ(ivec2 p){float d=texelFetch(tD,clamp(p,ivec2(0),ivec2(uS)-1),0).r;
#ifdef REV
return uZ.y/(d+uZ.x);
#else
return -uZ.y/(d*2.-1.+uZ.x);
#endif
}
vec3 vp(ivec2 p){float z=rawZ(p);return vec3(((vec2(p)+.5)/uS*2.-1.)*uT*z,-z);}
uniform vec3 uF;float tau(vec3 a,vec3 d,float t){float y=d.y*t/uF.y,k=abs(y)<1e-3?1.-.5*y:(1.-exp(-y))/y;return uF.x*exp(-max(a.y,0.)/uF.y)*t*k;}
float ign(vec2 p){return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));}
`;
const HALF=VIEW+`uniform sampler2DShadow sN,sF;uniform mat4 mN,mF;uniform float uSh;uniform float uMax;
float lit(vec3 w){float r=1.;vec3 a=(mN*vec4(w,1.)).xyz;if(all(lessThan(abs(a.xy-.5),vec2(.49))))r=textureLod(sN,a,0.);else{a=(mF*vec4(w,1.)).xyz;if(all(lessThan(abs(a.xy-.5),vec2(.49)))&&a.z<1.&&a.z>0.)r=textureLod(sF,a,0.);}return r;}
void main(){ivec2 ip=ivec2(gl_FragCoord.xy)*2;vec3 p=vp(ip);float z=-p.z,ao=1.,n0=ign(gl_FragCoord.xy);
 if(z<2500.){vec3 a=vp(ip+ivec2(2,0))-p,b=p-vp(ip-ivec2(2,0)),c=vp(ip+ivec2(0,2))-p,d=p-vp(ip-ivec2(0,2));vec3 n=normalize(cross(abs(a.z)<abs(b.z)?a:b,abs(c.z)<abs(d.z)?c:d));
  float R=mix(1.5,7.,smoothstep(25.,500.,z)),pr=min(R/z/uT.y*uS.y*.5,110.),s=0.;
  if(pr>2.){for(int i=0;i<NS;i++){float f=(float(i)+.5+n0*.6)/float(NS),g=float(i)*2.4+n0*6.2832;vec3 v=vp(ip+ivec2(vec2(cos(g),sin(g))*f*pr))-p;float vv=dot(v,v),q=max(R*R-vv,0.)/(R*R);s+=q*q*max((dot(v,n)-.012-z*.0012)/(sqrt(vv)+.02),0.);}
  ao=clamp(1.-s/float(NS)*2.5,0.,1.);ao=mix(ao,1.,smoothstep(1500.,2500.,z));}}
 vec3 dir=uR*(p/z);float L=length(dir),far=min(z*L,uMax),sum=0.,wt=0.;dir/=L;
 if(uSh>.5){float pt=0.;for(int i=0;i<MS;i++){float f=(float(i)+n0)/float(MS);f*=f;float t=far*f,dt=t-pt+.01;pt=t;vec3 w=uC+dir*t;float k=dt*exp(-max(w.y,0.)/uF.y);sum+=k*lit(w);wt+=k;}sum/=wt;}else sum=1.;
 o=vec4(ao,sum,min(z,60000.),1.);}`;
const BLUR=`uniform sampler2D tA;uniform vec2 uD;void main(){vec4 c=texture(tA,uv0);vec2 s=c.rg;float w=1.;for(int i=-3;i<=3;i++){if(i==0)continue;vec4 q=texture(tA,uv0+uD*float(i));float k=exp(-float(i*i)*.12)*max(0.,1.-abs(q.b-c.b)/(.03*c.b+.25));s+=q.rg*k;w+=k;}o=vec4(s/w,c.b,1.);}`;
const DOWN=`uniform sampler2D tA;uniform vec2 uD;uniform float uK;vec3 g(vec2 d){vec3 c=min(texture(tA,uv0+uD*d).rgb,vec3(40.));return uK>0.?c/(1.+max(c.r,max(c.g,c.b))*uK):c;}
void main(){vec3 c=g(vec2(0.))*.125+(g(vec2(-1.,-1.))+g(vec2(1.,-1.))+g(vec2(-1.,1.))+g(vec2(1.,1.)))*.125+(g(vec2(-2.,0.))+g(vec2(2.,0.))+g(vec2(0.,2.))+g(vec2(0.,-2.)))*.0625+(g(vec2(-2.,-2.))+g(vec2(2.,-2.))+g(vec2(-2.,2.))+g(vec2(2.,2.)))*.03125;o=vec4(max(c,0.),1.);}`;
const UP=`uniform sampler2D tA,tB;uniform vec2 uD;uniform float uK;void main(){vec3 c=texture(tA,uv0).rgb*4.;for(int i=0;i<4;i++){vec2 d=vec2(i<2?-1.:1.,(i&1)==0?-1.:1.);c+=texture(tA,uv0+uD*d).rgb+texture(tA,uv0+uD*vec2(d.x*float(i&1),d.y*float(1-(i&1)))).rgb*2.;}o=vec4(c/16.*uK+texture(tB,uv0).rgb,1.);}`;
const FINAL=VIEW+`uniform sampler2D tA,tH,tB;uniform vec3 uSun,uSc,uAc;uniform float uE,uTime,uMax,uNt,uSpd;
vec3 curve(vec3 x){x*=.60;return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.);}
void main(){ivec2 ip=ivec2(gl_FragCoord.xy);vec3 p=vp(ip);float z=-p.z;vec3 c=texelFetch(tA,ip,0).rgb;
 vec2 hs=vec2(textureSize(tH,0)),q=gl_FragCoord.xy*.5-.5,f=fract(q);ivec2 b=ivec2(floor(q));vec2 h=vec2(0.);float w=1e-5;for(int i=0;i<4;i++){ivec2 e=ivec2(i&1,i>>1);vec4 s=texelFetch(tH,clamp(b+e,ivec2(0),ivec2(hs)-1),0);float k=(e.x==1?f.x:1.-f.x)*(e.y==1?f.y:1.-f.y)+.02;k/=.02+abs(s.b-min(z,60000.))/(z*.05+.1);h+=s.rg*k;w+=k;}h/=w;
 bool sky=z>250000.;vec3 dir=uR*(p/z);float L=length(dir),t=z*L;dir/=L;
 if(sky)c+=mix(vec3(.050,.040,.060),vec3(.010,.020,.052),smoothstep(0.,.45,dir.y))*uNt;float lum=dot(c,vec3(.3,.59,.11));if(!sky)c*=mix(vec3(1.),pow(vec3(h.r),vec3(.92,1.,1.08)),1.-smoothstep(.6,3.,lum)*.7);
 // haze: thicker near sea level, glowing toward the sun, dark where buildings block the light
 float mu=dot(dir,uSun),g=.76,ph=.10+.16*(1.-g*g)/pow(1.+g*g-2.*g*mu,1.5)+.09*pow(max(mu,0.),3.);float full=sky?tau(uC,vec3(dir.x,max(dir.y,0.),dir.z),45000.)*mix(.95,.34,smoothstep(0.,.07,dir.y)):tau(uC,dir,t),near=tau(uC,dir,min(t,uMax)),a=1.-exp(-full),a1=min(a,1.-exp(-near));
 vec3 ins=uAc*a+uSc*ph*(a1*h.g*h.g+(a-a1));c=c*exp(-full*vec3(.86,1.,1.22))+ins;
 c=mix(c,texture(tB,uv0).rgb,.035);c*=uE;
 // colour grade: daylight balance, film contrast, strong colours held back, soft shoulder
 vec2 v=uv0-.5;c*=1.-dot(v,v)*.26;float l=dot(c,vec3(.2126,.7152,.0722));
 c=mix(c,c*vec3(1.045,1.0,.945),smoothstep(.06,.7,l)*(1.-uNt*.5));c=mix(c,vec3(l)*vec3(.93,1.,1.10),(1.-smoothstep(0.,.10,l))*.22);
 float mx=max(c.r,max(c.g,c.b)),sa=(mx-min(c.r,min(c.g,c.b)))/(mx+1e-4);c=max(mix(vec3(dot(c,vec3(.2126,.7152,.0722))),c,1.10-.36*smoothstep(.25,.95,sa)),0.);
 c=curve(c);c=mix(c,c*c*(3.-2.*c),.60);c=pow(c,vec3(1./2.2));c+=(ign(gl_FragCoord.xy+fract(uTime)*61.)-.5)*.004;o=vec4(c,dot(c,vec3(.3,.59,.11)));}`;
const MBL=VIEW+`uniform sampler2D tA;uniform mat4 uPv;uniform float uK,uNr;void main(){ivec2 ip=ivec2(gl_FragCoord.xy);vec3 p=vp(ip);float z=-p.z;vec4 c=texture(tA,uv0);if(z<uNr){o=c;return;}vec4 q=uPv*vec4(uR*p+uC,1.);vec2 d=(uv0-(q.xy/q.w*.5+.5))*uK;float l=length(d*uS);if(l<1.||q.w<=0.){o=c;return;}d*=min(1.,uS.x*.016/l);float j=ign(gl_FragCoord.xy)-.5,w=1.;for(int i=0;i<8;i++){vec2 u=uv0+d*((float(i)+.5+j)/8.-.5);if(u.x<0.||u.y<0.||u.x>1.||u.y>1.||rawZ(ivec2(u*uS))<uNr)continue;c+=texture(tA,u);w+=1.;}o=c/w;}`;
const AA=`uniform sampler2D tA;uniform vec2 uD;void main(){vec4 m=texture(tA,uv0);float a=textureLodOffset(tA,uv0,0.,ivec2(-1,-1)).a,b=textureLodOffset(tA,uv0,0.,ivec2(1,-1)).a,c=textureLodOffset(tA,uv0,0.,ivec2(-1,1)).a,d=textureLodOffset(tA,uv0,0.,ivec2(1,1)).a,lo=min(m.a,min(min(a,b),min(c,d))),hi=max(m.a,max(max(a,b),max(c,d)));
 if(hi-lo<max(.035,hi*.09)){vec3 s=texture(tA,uv0+vec2(uD.x,0.)).rgb+texture(tA,uv0-vec2(uD.x,0.)).rgb+texture(tA,uv0+vec2(0.,uD.y)).rgb+texture(tA,uv0-vec2(0.,uD.y)).rgb;o=vec4(clamp(m.rgb+(m.rgb-s*.25)*.38,0.,1.),1.);return;}
 vec2 r=vec2(-((a+b)-(c+d)),(a+c)-(b+d));r=clamp(r/(min(abs(r.x),abs(r.y))+max((a+b+c+d)*.03,.008)),-8.,8.)*uD;vec3 x=.5*(texture(tA,uv0-r/6.).rgb+texture(tA,uv0+r/6.).rgb),y=x*.5+.25*(texture(tA,uv0-r*.5).rgb+texture(tA,uv0+r*.5).rgb);float l=dot(y,vec3(.3,.59,.11));o=vec4(l<lo||l>hi?x:y,1.);}`;
// From the drawn size to the real pixels of the screen: a cubic filter that keeps edges, held inside the range of its neighbours, then contrast-aware sharpening.
const SCL=`uniform sampler2D tA;uniform vec2 uD;void main(){vec2 p=uv0/uD-.5,f=fract(p),b=(floor(p)+.5)*uD;vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f),w=w1+w2,m=b+uD*w2/w,a=b-uD,z=b+2.*uD;
 vec3 c=texture(tA,vec2(m.x,a.y)).rgb*w.x*w0.y+texture(tA,vec2(a.x,m.y)).rgb*w0.x*w.y+texture(tA,m).rgb*w.x*w.y+texture(tA,vec2(z.x,m.y)).rgb*w3.x*w.y+texture(tA,vec2(m.x,z.y)).rgb*w.x*w3.y;c/=w.x*w0.y+w0.x*w.y+w.x*w.y+w3.x*w.y+w.x*w3.y;
 vec3 q=texture(tA,b).rgb,r=texture(tA,b+vec2(uD.x,0.)).rgb,s=texture(tA,b+vec2(0.,uD.y)).rgb,t=texture(tA,b+uD).rgb;vec3 lo=min(min(q,r),min(s,t)),hi=max(max(q,r),max(s,t)),e=(hi-lo)*.12;o=vec4(clamp(c,lo-e,hi+e),1.);}`;
const SHP=`uniform sampler2D tA;uniform float uK;void main(){ivec2 p=ivec2(gl_FragCoord.xy),m=textureSize(tA,0)-1;vec3 c=texelFetch(tA,p,0).rgb,a=texelFetch(tA,clamp(p+ivec2(1,0),ivec2(0),m),0).rgb,b=texelFetch(tA,clamp(p-ivec2(1,0),ivec2(0),m),0).rgb,d=texelFetch(tA,clamp(p+ivec2(0,1),ivec2(0),m),0).rgb,e=texelFetch(tA,clamp(p-ivec2(0,1),ivec2(0),m),0).rgb;
 vec3 lo=min(c,min(min(a,b),min(d,e))),hi=max(c,max(max(a,b),max(d,e))),k=sqrt(clamp(min(lo,1.-hi)/max(hi,vec3(.002)),0.,1.));vec3 w=-k*uK;o=vec4(clamp((c+(a+b+d+e)*w)/(1.+4.*w),0.,1.),1.);}`;
export class FX{
  constructor(R){this.R=R;const rev=R.capabilities.reversedDepthBuffer,V2=()=>({value:new THREE.Vector2}),T=()=>({value:null});this.rev=rev;
    const view=this.view={tD:T(),uS:V2(),uT:V2(),uZ:V2(),uR:{value:new THREE.Matrix3},uC:{value:new THREE.Vector3},uF:{value:new THREE.Vector3(1.1e-4,700,0)}};
    const mk=(f,u,d={})=>new THREE.ShaderMaterial({glslVersion:THREE.GLSL3,vertexShader:VS,fragmentShader:H+f,uniforms:u,defines:{...d,...(rev?{REV:1}:{})},depthTest:false,depthWrite:false,toneMapped:false,blending:THREE.NoBlending});
    this.mk=mk;this.uMax={value:1500};this.half={...view,sN:T(),sF:T(),mN:{value:new THREE.Matrix4},mF:{value:new THREE.Matrix4},uSh:{value:1},uMax:this.uMax};
    this.mB=mk(BLUR,{tA:T(),uD:V2()});this.mD=mk(DOWN,{tA:T(),uD:V2(),uK:{value:0}});this.mU=mk(UP,{tA:T(),tB:T(),uD:V2(),uK:{value:.8}});
    this.fin={...view,tA:T(),tH:T(),tB:T(),uSun:{value:new THREE.Vector3},uSc:{value:new THREE.Color},uAc:{value:new THREE.Color},uE:{value:1},uTime:{value:0},uMax:this.uMax,uNt:{value:0},uSpd:{value:0}};this.mF=mk(FINAL,this.fin);this.mM=mk(MBL,{...view,tA:T(),uPv:{value:new THREE.Matrix4},uK:{value:.5},uNr:{value:0}});this.pv=new THREE.Matrix4;this.pc=new THREE.Vector3;this.mA=mk(AA,{tA:T(),uD:V2()});this.mS=mk(SCL,{tA:T(),uD:V2()});this.mP=mk(SHP,{tA:T(),uK:{value:.15}});
    this.cam=new THREE.OrthographicCamera(-1,1,1,-1,0,1);const g=new THREE.BufferGeometry;g.setAttribute('position',new THREE.Float32BufferAttribute([-1,-1,0,3,-1,0,-1,3,0],3));g.setAttribute('uv',new THREE.Float32BufferAttribute([0,0,2,0,0,2],2));this.q=new THREE.Mesh(g,this.mF);this.q.frustumCulled=false;this.s=new THREE.Scene;this.s.add(this.q);this.t=[];this.level=-1;this.w=this.h=0}
  // level 0 light, 1 medium, 2 full
  size(W,H,level,sc=1){const w=Math.max(16,Math.round(W*sc)),h=Math.max(16,Math.round(H*sc));if(w==this.w&&h==this.h&&level==this.level&&W==this.W)return;this.w=w;this.h=h;this.W=W;this.H=H;if(level!=this.level){this.level=level;this.mH?.dispose();this.mH=this.mk(HALF,this.half,{NS:[5,8,12][level],MS:[6,10,16][level]})}
    this.t.forEach(t=>{t.depthTexture?.dispose();t.dispose()});const rt=(w,h,o={})=>{const t=new THREE.WebGLRenderTarget(Math.max(1,w),Math.max(1,h),{type:THREE.HalfFloatType,depthBuffer:false,generateMipmaps:false,...o});this.t.push(t);return t};this.t=[];
    const d=new THREE.DepthTexture(w,h,THREE.FloatType);this.main=rt(w,h,{depthBuffer:true,samples:[0,2,4][level],depthTexture:d});this.main.texture.minFilter=this.main.texture.magFilter=THREE.LinearFilter;
    const a=w+1>>1,b=h+1>>1;this.a=[rt(a,b),rt(a,b)];this.b=[];let x=a,y=b;for(let i=0;i<6&&Math.min(x,y)>4;i++){this.b.push([rt(x,y),rt(x,y)]);x=x+1>>1;y=y+1>>1}this.ldr=rt(w,h,{type:THREE.UnsignedByteType});this.ld2=rt(w,h,{type:THREE.UnsignedByteType});this.ld3=rt(w,h,{type:THREE.UnsignedByteType});this.big=rt(W,H,{type:THREE.UnsignedByteType})}
  pass(m,t){this.q.material=m;this.R.setRenderTarget(t);this.R.render(this.s,this.cam)}
  render(scene,cam,p){const R=this.R,v=this.view,ac=R.autoClear;R.setRenderTarget(this.main);R.render(scene,cam);R.autoClear=false;
    const e=cam.projectionMatrix.elements;v.tD.value=this.main.depthTexture;v.uS.value.set(this.w,this.h);v.uT.value.set(1/e[0],1/e[5]);v.uZ.value.set(e[10],e[14]);v.uR.value.setFromMatrix4(cam.matrixWorld);v.uC.value.copy(cam.position);
    const h=this.half,N=p.near.shadow,F=p.far.shadow,ok=N.map&&F.map&&p.far.castShadow;h.uSh.value=ok?1:0;if(ok){h.sN.value=N.map.depthTexture;h.sF.value=F.map.depthTexture;h.mN.value.copy(N.matrix);h.mF.value.copy(F.matrix)}
    this.pass(this.mH,this.a[0]);const b=this.mB.uniforms;b.tA.value=this.a[0].texture;b.uD.value.set(1/this.a[0].width,0);this.pass(this.mB,this.a[1]);b.tA.value=this.a[1].texture;b.uD.value.set(0,1/this.a[0].height);this.pass(this.mB,this.a[0]);
    const d=this.mD.uniforms;let src=this.main;this.b.forEach(([t],i)=>{d.tA.value=src.texture;d.uD.value.set(1/src.width,1/src.height);d.uK.value=i?0:.05;this.pass(this.mD,t);src=t});
    const u=this.mU.uniforms;for(let i=this.b.length-2;i>=0;i--){u.tA.value=src.texture;u.tB.value=this.b[i][0].texture;u.uD.value.set(1/src.width,1/src.height);this.pass(this.mU,this.b[i][1]);src=this.b[i][1]}
    const f=this.fin;f.tA.value=this.main.texture;f.tH.value=this.a[0].texture;f.tB.value=src.texture;f.uSun.value.copy(p.dir);f.uSc.value.copy(p.sunCol);f.uAc.value.copy(p.amb);f.uE.value=p.exposure;f.uTime.value=p.time;f.uNt.value=p.night;v.uF.value.set(p.fog,p.fogH,0);
    this.pass(this.mF,this.ldr);let L=this.ldr;const mv=this.pc.distanceTo(cam.position);if(p.blur&&mv<60&&p.dt>0){const m=this.mM.uniforms;m.tA.value=L.texture;m.uPv.value.copy(this.pv);m.uK.value=Math.min(1,.5*Math.max(1,1/60/p.dt));m.uNr.value=p.ride||0;this.pass(this.mM,this.ld2);L=this.ld2}this.pv.multiplyMatrices(cam.projectionMatrix,cam.matrixWorldInverse);this.pc.copy(cam.position);this.mA.uniforms.tA.value=L.texture;this.mA.uniforms.uD.value.set(1/this.w,1/this.h);this.pass(this.mA,this.ld3);let Q=this.ld3;if(this.w!=this.W){this.mS.uniforms.tA.value=Q.texture;this.mS.uniforms.uD.value.set(1/this.w,1/this.h);this.pass(this.mS,this.big);Q=this.big}this.mP.uniforms.tA.value=Q.texture;this.mP.uniforms.uK.value=this.w!=this.W?.17:.10;this.pass(this.mP,null);R.autoClear=ac}
}

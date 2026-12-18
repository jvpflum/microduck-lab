# Original bell score (synthesised here) plus the voiceover. Timeline matches shots.py.
import numpy as np,wave
SR=48000; T=31.7; n=int(SR*T); L=np.zeros(n); R=np.zeros(n); rng=np.random.default_rng(5)
def add(x,t,g=1,p=0):
    i=int(t*SR); x=x[:max(0,n-i)]; L[i:i+len(x)]+=x*g*np.cos((p+1)*np.pi/4); R[i:i+len(x)]+=x*g*np.sin((p+1)*np.pi/4)
def bell(f,d=2.6,b=1.):
    t=np.arange(int(d*SR))/SR; return sum(a*np.sin(2*np.pi*f*r*t+ph)*np.exp(-t*k) for r,a,k,ph in((1,1,2.2,0),(2.0,.45*b,3.4,.3),(3.01,.28*b,5.2,1),(4.2,.14*b,8,2),(5.43,.07*b,12,.5)))*np.minimum(1,t/.002)
def pad(f,d):
    t=np.arange(int(d*SR))/SR; e=np.minimum(1,t/.9)*np.minimum(1,(d-t)/1.1); return e*sum(np.sin(2*np.pi*f*(1+c)*t+2*np.pi*rng.random())*a/h for c in(-.0016,.0011,.0027) for h,a in((1,1),(2,.5),(3,.18)))/3
def sleigh():
    t=np.arange(int(.16*SR))/SR; return sum(np.sin(2*np.pi*f*t+rng.random()*6)*np.exp(-t*rng.uniform(22,40)) for f in rng.uniform(4200,9800,9))/9
N=lambda m:440*2**((m-69)/12); bpm=126; q=60/bpm; bar=4*q
# "Jingle Bells" chorus (James Pierpont, 1857, public domain), arranged and played here: bells, strings, plucked bass, horn, sleigh bells
E,F_,G,C,D,A=76,77,79,72,74,81
mel=[[(0,E),(1,E),(2,E)],[(0,E),(1,E),(2,E)],[(0,E),(1,G),(2,C),(3.5,D)],[(0,E)],[(0,F_),(1,F_),(2,F_),(3.5,F_)],[(0,F_),(1,E),(2,E),(3,E),(3.5,E)],[(0,E),(1,D),(2,D),(3,E)],[(0,D),(2,G)],
     [(0,E),(1,E),(2,E)],[(0,E),(1,E),(2,E)],[(0,E),(1,G),(2,C),(3.5,D)],[(0,E)],[(0,F_),(1,F_),(2,F_),(3.5,F_)],[(0,F_),(1,E),(2,E),(3,E),(3.5,E)],[(0,G),(1,G),(2,F_),(3,D)],[(0,C),(2,84),(2.02,79),(2.04,76)]]
Cc,Ff,Gg,Dd=(0,4,7),(5,9,12),(7,11,14),(2,6,9)
ch=[Cc,Cc,Cc,Cc,Ff,Cc,Dd,Gg,Cc,Cc,Cc,Cc,Ff,Cc,Gg,Cc]
def horn(f,d):
    t=np.arange(int(d*SR))/SR; e=np.minimum(1,t/.05)*np.minimum(1,(d-t)/.10); v=1+.004*np.sin(2*np.pi*5.2*t)*np.minimum(1,t/.3); p=2*np.pi*f*np.cumsum(v)/SR; return e*sum(a*np.sin(h*p) for h,a in((1,1),(2,.55),(3,.30),(4,.13),(5,.06)))/2
def pluck(f,d=.55):
    t=np.arange(int(d*SR))/SR; return (np.sin(2*np.pi*f*t)+.4*np.sin(4*np.pi*f*t)*np.exp(-t*9)+.15*np.sin(6*np.pi*f*t)*np.exp(-t*16))*np.exp(-t*5.5)*np.minimum(1,t/.004)
for b,c in enumerate(ch):
    t0=.35+b*bar
    for k in c: add(pad(N(60+k),bar+.7),t0-.15,.040,(k%5-2)/4); add(pad(N(72+k),bar+.7),t0-.15,.016,-(k%5-2)/4)
    for e in range(4): add(pluck(N(36+(c[0] if e%2==0 else c[0]+7 if c[0]<5 else c[0]-5))),t0+e*q,.15)
    for e in (1,3): [add(pluck(N(60+k),.22),t0+e*q,.035,.3) for k in c]
    ns=mel[b]
    for z,(o,m_) in enumerate(ns):
        add(bell(N(m_)),t0+o*q,.085,rng.uniform(-.3,.3)); add(bell(N(m_+12),1.4,.5),t0+o*q,.030,.4)
        if b>=8: d_=((ns[z+1][0] if z+1<len(ns) else 4)-o)*q; add(horn(N(m_-12),max(.16,d_*.92)),t0+o*q,.055,-.35)
    for e in range(8): add(sleigh(),t0+e*q/2,.17 if e%2==0 else .085,.25)
# reverb: short synthetic hall
m=int(1.9*SR); e=np.exp(-np.arange(m)/SR*3.1)
def rv(x,s): h=np.random.default_rng(s).normal(size=m)*e; h[:int(.012*SR)]=0; k=len(x)+m; return np.fft.irfft(np.fft.rfft(x,k)*np.fft.rfft(h,k),k)[:len(x)]/np.sqrt((h**2).sum())
L,R=L+.30*rv(L,1),R+.30*rv(R,2)
# soft wind, and the thump of the dropped present at 19.25 s
w=np.fft.irfft(np.fft.rfft(rng.normal(size=n))*(lambda f:np.exp(-((f-380)/260)**2))(np.fft.rfftfreq(n,1/SR)),n); w/=abs(w).max(); g=.5+.5*np.sin(2*np.pi*np.arange(n)/SR/7.3); L+=w*.030*g; R+=np.roll(w,900)*.030*g
t=np.arange(int(.3*SR))/SR; th=np.sin(2*np.pi*(70+60*np.exp(-t*40))*t)*np.exp(-t*18)+.25*np.random.default_rng(1).normal(size=len(t))*np.exp(-t*45); DROP=17.5+(9.74-8.35)
V=np.zeros(n);
for k,at in((1,1.0),(2,5.15),(3,9.85),(4,13.65),(5,17.75),(6,23.6),(7,26.75)):
    f=wave.open('vo/f_l%d.wav'%k); a=np.frombuffer(f.readframes(f.getnframes()),'<i2')/32768; y=np.interp(np.arange(int(len(a)*2))/2,np.arange(len(a)),a); i=int(at*SR); V[i:i+len(y)]+=y; print(k,at,'->',round(at+len(y)/SR,2))
# ducks: a buzzy source through a nasal, opening-and-closing bill
def quack(f0,d=.17,sd=0):
    r=np.random.default_rng(sd); m=int(d*SR); t=np.arange(m)/SR; u=t/d; f=f0*(1.12-.34*u+.10*np.sin(np.pi*u))*(1+.02*np.interp(t,np.arange(0,d+.01,.01),r.normal(size=len(np.arange(0,d+.01,.01))))); ph=np.cumsum(f)/SR; x=((ph%1)<.22)*1.-.22+.10*r.normal(size=m); x*=1+.35*np.sin(2*np.pi*ph/2); X=np.fft.rfft(x,2*m); fr=np.fft.rfftfreq(2*m,1/SR); y=0
    for k_,(a,c1,c2,bw) in enumerate(((1,1050,1250,170),(.8,1900,2150,240),(.35,3000,3200,380))):
        for w_,cc in((1-u,c1),(u,c2)): y=y+w_*np.fft.irfft(X*a/(1+((fr-cc)/bw)**2),2*m)[:m]
    y*=np.minimum(1,t/.012)*np.minimum(1,(d-t)/.05)**1.2; return y/abs(y).max()
Q=np.zeros((2,n)); QT=[]
def qk(t_,f0,g,p,d=.17):
    y=quack(f0,d,len(QT))*g; i_=int(t_*SR); y=y[:n-i_]; Q[0,i_:i_+len(y)]+=y*np.cos((p+1)*np.pi/4); Q[1,i_:i_+len(y)]+=y*np.sin((p+1)*np.pi/4); QT.append(t_)
busy=lambda t_:np.abs(V[int(max(0,t_-.10)*SR):int((t_+.28)*SR)]).max()>.02
DK=((262,-.5),(330,-.2),(294,.1),(392,.35),(235,.6)); rq=np.random.default_rng(12); t_=.45
while t_<29.6:
    f0,p=DK[rq.integers(5)]
    if busy(t_): (qk(t_,f0,.055,p) if rq.random()<.6 else None)   # soft ones under the voice
    else: [qk(t_+k_*.21,f0*(1-.03*k_),.20-.03*k_,p) for k_ in range(int(rq.choice([1,2,2,3]))) if not busy(t_+k_*.21)]
    t_+=rq.uniform(.45,1.05)
for k_,(f0,p) in enumerate(DK): qk(30.0+.07*k_,f0,.16,p,.24)      # all five answer at the end
print('quacks at',np.round(QT,1))
env=np.convolve(np.abs(V),np.ones(9600)/9600,'same'); duck=1-.52*np.clip(env/.035,0,1); k=np.ones(7200)/7200; duck=np.convolve(duck,k,'same')
mu=max(abs(L).max(),abs(R).max()); L,R=L/mu*.62*duck,R/mu*.62*duck; i=int(DROP*SR); L[i:i+len(th)]+=th*.30; R[i:i+len(th)]+=th*.22
L+=Q[0]+.12*rv(Q[0],6); R+=Q[1]+.12*rv(Q[1],7); vr=rv(V,4)*.07; L+=V*.80+vr; R+=V*.80+vr; f=np.ones(n); a=int(1.6*SR); f[-a:]=np.linspace(1,0,a)**1.5; L*=f;R*=f; o=np.stack([L,R],1); o=np.tanh(o*1.05)/np.tanh(1.05); print('peak',abs(o).max()); o*=.92/abs(o).max()
w=wave.open('mix.wav','wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((o*32767).astype('<i2').tobytes()); w.close()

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
N=lambda m:440*2**((m-69)/12); bpm=100; q=60/bpm; bar=4*q
ch=[(0,4,7),(9-12,0,4),(5-12,9-12,0),(7-12,11-12,2)]*2+[(0,4,7),(4-12,7-12,11-12),(5-12,9-12,0),(7-12,11-12,2),(0,4,7)]  # C Am F G ... original tune
mel=[[(0,76),(1,79),(2,84),(3,83)],[(0,81),(1.5,79),(2,76)],[(0,77),(1,81),(2,84),(3,81)],[(0,79),(2,74),(3,76)],[(0,79),(.5,81),(1,84),(2,88),(3,86)],[(0,84),(1.5,83),(2,81)],[(0,81),(1,84),(2,89),(3,88)],[(0,86),(2,83),(3,79)],[(0,84),(1,79),(2,76),(3,79)],[(0,83),(1.5,79),(2,76)],[(0,77),(1,81),(2,84),(3,86)],[(0,86),(1,83),(2,86),(3,91)],[(0,88),(.02,84),(.04,79),(2,96)]]
for b,c in enumerate(ch):
    t0=.35+b*bar
    for k in c: add(pad(N(60+k),bar+1.1),t0-.2,.034,(k%5-2)/4)
    add(pad(N(36+c[0]%12),bar+.8),t0,.05)
    for o,m in mel[b]: add(bell(N(m)),t0+o*q,.085,rng.uniform(-.5,.5));
    if b<12:
        for e in range(8): add(bell(N(72+c[[0,1,2,1][e%4]]%12),1.1,.6),t0+e*q/2,.022,(-1)**e*.6)
        for e in range(8): add(sleigh(),t0+e*q/2,.16 if e%2==0 else .085,.25)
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
env=np.convolve(np.abs(V),np.ones(9600)/9600,'same'); duck=1-.52*np.clip(env/.035,0,1); k=np.ones(7200)/7200; duck=np.convolve(duck,k,'same')
mu=max(abs(L).max(),abs(R).max()); L,R=L/mu*.62*duck,R/mu*.62*duck; i=int(DROP*SR); L[i:i+len(th)]+=th*.30; R[i:i+len(th)]+=th*.22
vr=rv(V,4)*.07; L+=V*.80+vr; R+=V*.80+vr; f=np.ones(n); a=int(1.6*SR); f[-a:]=np.linspace(1,0,a)**1.5; L*=f;R*=f; o=np.stack([L,R],1); o=np.tanh(o*1.05)/np.tanh(1.05); print('peak',abs(o).max()); o*=.92/abs(o).max()
w=wave.open('mix.wav','wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((o*32767).astype('<i2').tobytes()); w.close()

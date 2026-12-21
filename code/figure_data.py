import json,sys
from fractions import Fraction as Q
import verify as V
c=json.load(open('certificates.json'))
for nm,ds in (('A',('1/2','101/200')),('B',('101/200','1059/2000'))):
    k=c[nm]['order'];F=V.apply_functional(k,V.read_functional(k,c[nm]['functional']))
    P,R,den=V.finite_sum(0,F);s2=2**.5
    I=V.split_parity(F)[0]
    for d in ds:
        d=Q(d);v0=float(sum(x*d**e[2] for e,x in I.items() if e[0]==e[1]==0))
        out=[]
        for i in range(0,61):
            D=Q(1)+Q(i,20)
            q=Q(1)
            for a,b in den:q*=a*D+b
            f=lambda G:sum(x*D**e[0]*d**e[1] for e,x in G.items())
            val=(float(f(P)/q)+s2*float(f(R)/q))*(3-2*s2)**float(D)/v0
            out.append('(%.2f,%.5g)'%(float(D),val))
        print(nm,d,''.join(out))

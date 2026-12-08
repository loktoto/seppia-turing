from collections import Counter
import sys,re
dur=Counter()
counts=Counter()
with open(sys.argv[1],errors='replace') as f:
    for line in f:
        s=line.rstrip().split('\t')
        if s[0]!='kernel' or (len(sys.argv)>2 and s[4]=='0'):continue
        name=s[-1]
        key=re.sub(r'^.*?GLOBAL__N_1','',name).split('ILi')[0][:105]
        dur[key]+=int(s[2])-int(s[1])
        counts[key]+=1
for k,t in dur.most_common(25):
    print(f'{100*t/sum(dur.values()):5.1f}% {counts[k]:7d} {t/counts[k]/1e3:7.2f} us {k}')
print('total kernel seconds',sum(dur.values())/1e9)

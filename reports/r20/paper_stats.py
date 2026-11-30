import json, numpy as np
from sklearn.metrics import confusion_matrix
P=json.load(open('reports/r20/test/preds-test.json')); R=json.load(open('reports/r20/test/results-test.json'))
V=json.load(open('reports/r20/pc-val/results-val.json'))
S=json.load(open('reports/r20/test/significance-test.json'))['pairs']
B=json.load(open('reports/r20/test/significance-test-vs-baseline.json'))['pairs']
for k in R: print(k, 'val',round(V[k]['accuracy'],3),round(V[k]['macro_f1'],3),'test',round(R[k]['accuracy'],4),round(R[k]['macro_f1'],3),R[k]['size_mb'],R[k]['ms_per_photo_cpu'],R[k]['parameters'])
# Holm over the 4 app-model comparisons used in the paper
fam=['baseline-logreg','mobilenet_v2-lastblock','mobilenet_v2-full-strong','resnet50-full-strong']
ps=sorted([(S[k]['p_value'],k) for k in fam]); m=len(ps); run=0
for i,(p,k) in enumerate(ps):
    run=max(run,min(1,(m-i)*p)); print('APP vs',k,S[k]['ref_only_right'],S[k]['other_only_right'],'p=%.4g holm=%.4g'%(p,run))
for k,v in B.items(): print('BASE vs',k,'base_only',v['ref_only_right'],'other_only',v['other_only_right'],'p=%.4g'%v['p_value'])
pc=R['efficientnet_b0-full-strong']['per_class_f1']
print('>=0.90:',sum(v>=0.90 for v in pc.values()), 'perfect:',[k for k,v in pc.items() if v>=0.9995])
for k,v in sorted(pc.items(),key=lambda x:x[1]): print('  %-20s %.3f'%(k,v))
classes=sorted(pc.keys()); y=np.array(P['y']); p=np.array(P['efficientnet_b0-full-strong'])
import os
classes=sorted(os.listdir('data/filtered/test'))
cm=confusion_matrix(y,p,labels=range(20))
def row(c):
    i=classes.index(c); print(c,'n=',cm[i].sum(),'right',cm[i,i],'out:',{classes[j]:int(cm[i,j]) for j in range(20) if j!=i and cm[i,j]},'in:',{classes[j]:int(cm[j,i]) for j in range(20) if j!=i and cm[j,i]})
for c in ['Mudfish','Snakehead','Grass Carp','Indian Carp','Climbing Perch','Silver Carp','Big Head Carp']: row(c)

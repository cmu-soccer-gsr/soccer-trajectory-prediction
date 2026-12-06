#!/usr/bin/env python3
"""
Kit-colour role fix. The baseline detector calls players in a yellow kit "referee". If a clip
has more than 2 "referees" per frame (median), cluster the referee tracks by shirt colour
(2-means, weighted by track length); the larger cluster is a team kit, and its tracks become
players of the team with fewer detected players. Adds [role, team, role_ok] after the fix to
every row of who.json (role_ok is checked against the labels, for display only).

    python dashboard/tools/role_fix.py --who dashboard/clips/047/who.json --clip dashboard/clips/047/clip.json --kit kit_047.json
"""
import argparse, json, numpy as np, collections
ap = argparse.ArgumentParser()
ap.add_argument('--who', required=True); ap.add_argument('--clip', required=True); ap.add_argument('--kit', default=None)
A = ap.parse_args()
def iou(a,b):
    iw=max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]));ih=max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]));i=iw*ih;u=a[2]*a[3]+b[2]*b[3]-i;return i/u if u>0 else 0
if True:
    cid, wp, cp, kp = A.who, A.who, A.clip, A.kit
    w=json.load(open(wp)); c=json.load(open(cp)); kit=json.load(open(kp)) if kp else {}
    refpf=np.median([sum(e[6]==2 for e in fr) for fr in w['frames']])
    rows=collections.Counter(e[0] for fr in w['frames'] for e in fr if e[6]==2)
    relabel={}
    if refpf>2 and kit:
        ids=[t for t in rows if str(t) in kit]; X=np.array([kit[str(t)][:3] for t in ids]); wt=np.array([rows[t] for t in ids],float)
        # 2-means on kit colour, weighted
        cen=X[[int(np.argmax(wt)), int(np.argmax(((X-X[np.argmax(wt)])**2).sum(1)))]].copy()
        for _ in range(20):
            lab=((X[:,None]-cen[None])**2).sum(2).argmin(1)
            for j in range(2):
                if (lab==j).any(): cen[j]=(X[lab==j]*wt[lab==j,None]).sum(0)/wt[lab==j].sum()
        big=int(np.argmax([wt[lab==j].sum() for j in range(2)]))
        tr=collections.Counter(e[5] for fr in w['frames'] for e in fr if e[6]==0 and e[5] in (0,1))
        team=min((0,1),key=lambda t:tr[t])
        relabel={t:team for t,l in zip(ids,lab) if l==big}
    n=0
    for f,fr in enumerate(w['frames']):
        gt=c['frames'][f]
        for e in fr:
            role,team=e[6],e[5]
            if e[0] in relabel: role,team=0,relabel[e[0]]
            best,bi=0,None
            for g in gt:
                v=iou(e[1:5],g[1:5])
                if v>best: best,bi=v,g
            gr=c['tracks'][str(bi[0])]['role'] if bi and best>=.5 else None
            RN=['player','goalkeeper','referee']
            rok=None if gr is None and role!=1 else (int(gr==RN[role]) if gr else 0)
            e[12:]=[role,team,rok]; n+= rok==0
    before=sum(e[11]==0 for fr in w['frames'] for e in fr)
    print(cid,'ref/frame',refpf,'relabelled tracks',len(relabel),'role errors',before,'->',n)
    w['fix']={'tracks':sorted(relabel), 'refPerFrame':refpf}
    json.dump(w,open(wp,'w'),separators=(',',':'))

import os
import csv, re, hashlib, collections, random
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
csv.field_size_limit(20_000_000)

def prepare(limit=1500):
    # Reservoir per class and source. Scan the entire input even in quick mode.
    rng=random.Random(42)
    counts=collections.Counter()
    pools=collections.defaultdict(list)
    for p in sorted(Path(os.getenv('MAIL_DATA_DIR', '.')).glob('archive*/**/*.csv')):
        source=p.parent.name+'/'+p.stem
        with p.open(encoding='utf-8-sig',errors='replace',newline='') as f:
            cols=next(csv.reader(f))
            synthetic='llm-generated' in source
            rows=(line.rstrip().rsplit(',',1) for line in f) if synthetic else csv.reader(f)
            for row in rows:
                if p.name=='df.csv' and row and row[0]=='2':
                    counts[source,'excluded spam 2']+=1
                    continue
                if len(row)!=len(cols) or row[-1 if synthetic else cols.index('label')] not in ('0','1'):
                    counts[source,'invalid']+=1
                    continue
                d=dict(zip(cols,row))
                if synthetic:
                    counts[source,'raw '+d['label']]+=1
                    d['text']=d['text'].strip('"').replace('""','"')
                y=int(p.stem=='phishing') if synthetic else int(d['label'])
                t=' '.join(d.get('text',d.get('subject','')+' '+d.get('body','')).split())
                if len(t)<10:
                    counts[source,'short']+=1
                    continue
                key=source,str(y)
                counts[key]+=1
                a=pools[key]
                i=rng.randrange(counts[key])
                if limit and len(a)>=limit and i>=limit: continue
                fingerprint=re.sub(r'https?://\S+|\d+',' ',t.lower())
                record=(source,t,y,hashlib.sha256(' '.join(fingerprint.split()).encode()).hexdigest())
                if not limit or len(a)<limit: a.append(record)
                else: a[i]=record
    audit=pd.DataFrame([(s,k,n) for (s,k),n in counts.items()],columns=['source','category','count'])
    audit.to_csv('audit.csv',index=False)
    df=pd.DataFrame([r for a in pools.values() for r in a],columns=['source','text','y','key'])
    df=df[df.groupby('key').y.transform('nunique')==1].drop_duplicates('key')
    syn=df.source.str.startswith('llm')
    real=df[~syn]
    def split(d,size):
        return train_test_split(d,test_size=size,random_state=42,stratify=d.source+'_'+d.y.astype(str))
    train,tmp=split(real,.3)
    val,test=split(tmp,.5)
    return train,val,test,df[syn]

if __name__=='__main__':
    for d in prepare(): print(d.groupby(['source','y']).size())



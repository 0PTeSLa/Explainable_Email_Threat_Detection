import re, unicodedata, ipaddress, joblib, requests, tldextract
from pathlib import Path
from email import policy, message_from_bytes
from email.utils import parseaddr
from urllib.parse import urlsplit
from bs4 import BeautifulSoup
from rapidfuzz.distance import Levenshtein,JaroWinkler
import dns.resolver
import pandas as pd
extract=tldextract.TLDExtract(suffix_list_urls=(),cache_dir=None,include_psl_private_domains=True)
def domain(s):
    return extract(s).top_domain_under_public_suffix or s
def host(u):
    try: return urlsplit(u if '://' in u else 'https://'+u).hostname or ''
    except ValueError: return ''
def address(s):
    a=parseaddr(str(s))[1]
    return a.rsplit('@',1)[-1].lower() if '@' in a else ''
def parse(raw):
    m=message_from_bytes(raw,policy=policy.default)
    urls=[]
    body=[]
    for part in m.walk():
        if part.get_content_type() not in ('text/plain','text/html') or part.get_content_disposition()=='attachment': continue
        s=part.get_content()
        if part.get_content_type()=='text/html':
            html=BeautifulSoup(s,'html.parser')
            urls.extend(a['href'] for a in html.select('a[href]') if re.match('https?://',a['href'],re.I))
            s=html.get_text(' ',strip=True)
        body.append(s)
    t=' '.join([str(m.get('Subject',''))]+body)
    urls+=re.findall(r"""(?:https?://|www\.)[^\s<>"']+""",t,re.I)
    return m,t.strip(),list(dict.fromkeys(urls))

def features(value,kind,reply=''):
    if kind=='url':
        h=host(value)
        try: ipaddress.ip_address(h); ip=1
        except ValueError: ip=0
        return dict(length=len(value),dots=h.count('.'),ip=ip,puny=int('xn--' in h),
            at=int('@' in value),escapes=value.count('%'),keywords=len(re.findall('verify|login|password|secure|wallet',value.lower())))
    h=address(value)
    name=unicodedata.normalize('NFKC',extract(h).domain).casefold()
    grams=lambda s:set(zip(s,s[1:]))
    def similar(b):
        a,c=grams(name),grams(b)
        return (Levenshtein.normalized_similarity(name,b),JaroWinkler.normalized_similarity(name,b),len(a&c)/max(1,len(a|c)))
    brands=['paypal','microsoft','apple','google','amazon']
    lev,jw,ng=max(map(similar,brands))
    return dict(length=len(h),lev=lev,jaro=jw,ngram=ng,puny=int('xn--' in h),
        mismatch=int(bool(address(reply)) and domain(address(reply))!=domain(h)),
        lookalike=int((lev>=.7 or jw>.88) and domain(h) not in [b+'.com' for b in brands]))
def fit_structured(kind,path):
    from xgboost import XGBClassifier
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import classification_report
    d=pd.read_csv(path).fillna('')
    groups=[domain(host(v) if kind=='url' else address(v)) for v in d.value]
    X=pd.DataFrame([features(v,kind,r) for v,r in zip(d.value,d.get('reply',pd.Series(['']*len(d))))])
    i,j=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,d.label,groups))
    assert all(set(d.label.iloc[k])=={0,1} for k in [i,j]),'Need more independently labelled domains'
    model=XGBClassifier(n_estimators=80,max_depth=4,n_jobs=4).fit(X.iloc[i],d.label.iloc[i])
    print(classification_report(d.label.iloc[j],model.predict(X.iloc[j])))
    joblib.dump(model,kind+'.joblib')
    return model,X.iloc[j]
def checks(raw,m,online,smtp=None):
    out=dict(SPF='Unknown',DKIM='Unknown',DMARC='Unknown')
    h=address(m.get('From',''))
    if not online or not h or not re.fullmatch('[a-z0-9.-]+',h): return out
    try:
        out['MX']=', '.join(str(x.exchange) for x in dns.resolver.resolve(h,'MX',lifetime=3))
    except Exception: out['MX']='Unavailable'
    try:
        r=requests.get('https://rdap.org/domain/'+domain(h),timeout=4,allow_redirects=False)
        out['RDAP']=r.json()['ldhName'] if r.ok else 'Redirect or unavailable'
    except Exception: out['RDAP']='Unavailable'
    if smtp:
        import spf
        out['SPF']=spf.check2(**smtp)[0]
    if m.get('DKIM-Signature'):
        import dkim
        try:
            out['DKIM']='pass' if dkim.verify(raw,timeout=4) else 'Unverified'
            signer=re.search(r'(?:^|;)\s*d=([^;\s]+)',str(m['DKIM-Signature']),re.I)
            if signer and signer[1].lower()==h and out['DKIM']=='pass' and len(m.get_all('From'))==1:
                records=[''.join(s.decode() for s in x.strings) for x in dns.resolver.resolve('_dmarc.'+h,'TXT',lifetime=3)]
                if len([x for x in records if x.startswith('v=DMARC1;')])==1: out['DMARC']='Aligned DKIM and policy found (partial)'
        except Exception: pass
    return out

def verdict(score):
    return [('Safe','No significant threats detected in available evidence'),('Suspicious','Verify the sender before interacting'),('Malicious','Avoid links, attachments and replies')][int(score>=30)+int(score>=70)]

def scan(raw=None,url=None,online=False,smtp=None):
    scores,why,auth={},[],{}
    if url: urls=[url.strip()]
    else:
        m,t,urls=parse(raw)
        if t:
            scores['content']=100*joblib.load('content.joblib').predict_proba([t])[0,1]
            if scores['content']>=50: why.append('Text resembles flagged training emails. This includes spam.')
        auth=checks(raw,m,online,smtp)
        if auth['SPF']=='fail': scores['authentication']=80; why.append('SPF failed for supplied SMTP context')
        elif auth['DMARC'].startswith('Aligned'): scores['authentication']=0
        if address(m.get('From','')):
            f=features(str(m['From']),'sender',str(m.get('Reply-To','')))
            scores['sender']=structured(f,'sender',why)
    if urls:
        if not any(host(u) for u in urls): raise ValueError('Invalid URL')
        scores['url']=max(structured(features(u,'url'),'url',why) for u in urls[:100])
        if len(urls)>100: why.append('Only the first 100 links were checked')
    weights=dict(content=40,url=30,sender=15,authentication=15)
    total=sum(weights[k] for k in scores)
    if not total: raise ValueError('No analyzable evidence')
    score=round(sum(weights[k]*s for k,s in scores.items())/total)
    if max(scores.get('sender',0),scores.get('url',0))>=70: score=max(score,30)
    label,advice=verdict(score)
    return dict(score=score,verdict=label,advice=advice,coverage=total,scores=scores,findings=list(dict.fromkeys(why)),checks=auth,links=len(urls))
def structured(f,kind,why):
    w=dict(ip=40,puny=30,at=35,keywords=15,lookalike=70,mismatch=35)
    active=[k for k in w if f.get(k)]
    why.extend(kind+' indicator: '+k for k in active)
    path=Path(kind+'.joblib')
    if path.exists(): return 100*joblib.load(path).predict_proba(pd.DataFrame([f]))[0,1]
    why.append(kind+' uses heuristic rules')
    return min(100,sum(f[k]*w[k] for k in active)+20*(f['length']>100))



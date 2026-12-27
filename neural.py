import re, collections, os, zipfile, requests, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from train import metrics
os.environ['HF_HOME']=str(Path('.cache/huggingface').resolve())
from transformers import AutoTokenizer,AutoModelForSequenceClassification
device='cuda' if torch.cuda.is_available() else 'cpu'
names={'BERT':'google-bert/bert-base-uncased','RoBERTa':'FacebookAI/roberta-base',
       'DistilBERT':'distilbert/distilbert-base-uncased','ModernBERT':'answerdotai/ModernBERT-base',
       'DeBERTa':'microsoft/deberta-v3-base'}
def tokens(t): return re.findall(r'\w+|[^\w\s]',t.lower())[:256]
def glove(vocab):
    path=Path('glove.6B.zip')
    if not path.exists():
        with requests.get('https://nlp.stanford.edu/data/glove.6B.zip',stream=True,timeout=90) as r:
            r.raise_for_status()
            with open('glove.part','wb') as f:
                for chunk in r.iter_content(1048576): f.write(chunk)
        Path('glove.part').rename(path)
    w=torch.randn(len(vocab)+2,100)*.03
    w[0]=0
    with zipfile.ZipFile(path).open('glove.6B.100d.txt') as f:
        for line in f:
            word,rest=line.decode().split(' ',1)
            if word in vocab: w[vocab[word]]=torch.from_numpy(np.fromstring(rest,sep=' ',dtype=np.float32))
    return w
class Attention(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.emb=nn.Embedding.from_pretrained(w,freeze=False,padding_idx=0)
        self.rnn=nn.LSTM(100,64,bidirectional=True,batch_first=True)
        self.att=nn.Linear(128,1)
        self.fc=nn.Linear(128,2)
    def forward(self,x):
        h,_=self.rnn(self.emb(x))
        a=self.att(h).masked_fill((x==0).unsqueeze(-1),-1e9).softmax(1)
        return self.fc((h*a).sum(1))

def run(name,data,epochs=2,batch=4):
    torch.manual_seed(42)
    tr,va,te,sy=data
    recurrent=name=='BiLSTM'
    if recurrent:
        counts=collections.Counter(w for t in tr.text for w in tokens(t))
        vocab={w:i+2 for i,(w,_) in enumerate(counts.most_common(40000))}
        model=Attention(glove(vocab))
        def predict(text):
            seq=[torch.tensor([vocab.get(w,1) for w in tokens(t)] or [1]) for t in text]
            return model(nn.utils.rnn.pad_sequence(seq,batch_first=True).to(device))
    else:
        tok=AutoTokenizer.from_pretrained(names[name])
        model=AutoModelForSequenceClassification.from_pretrained(names[name],num_labels=2,attn_implementation='eager')
        def predict(text):
            return model(**tok(list(text),padding=True,truncation=True,max_length=256,return_tensors='pt').to(device)).logits
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001 if recurrent else 2e-5)
    def loader(d,shuffle=False):
        return DataLoader(list(zip(d.text,d.y)),batch_size=batch,shuffle=shuffle)
    for epoch in range(epochs):
        model.train()
        for text,y in loader(tr,True):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(predict(text),y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            for part,d in [('validation',va)] + ([('test',te),('synthetic',sy)] if epoch==epochs-1 else []):
                p=torch.cat([predict(x).softmax(1)[:,1].cpu() for x,_ in loader(d)]).numpy()
                print(metrics(name+' '+part,d,p))
    if recurrent:
        torch.save((model.state_dict(),vocab),'BiLSTM.pt')
        return
    model.save_pretrained(name)
    tok.save_pretrained(name)
    from captum.attr import LayerIntegratedGradients
    x=tok(va.text.iloc[0],return_tensors='pt',truncation=True,max_length=96).to(device)
    ig=LayerIntegratedGradients(lambda ids:model(input_ids=ids,attention_mask=x.attention_mask).logits[:,1],model.get_input_embeddings())
    attr=ig.attribute(x.input_ids,baselines=torch.full_like(x.input_ids,tok.pad_token_id),n_steps=16,internal_batch_size=1)
    return sorted(zip(tok.convert_ids_to_tokens(x.input_ids[0]),attr.sum(-1)[0].tolist()),key=lambda a:abs(a[1]),reverse=True)[:12]


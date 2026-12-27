import streamlit as st
from scanner import scan
st.set_page_config(page_title='Mail risk review')
st.title('Mail risk review')
st.caption('Experimental screening · Spam can score highly. No attachment scanning or guarantee of safety.')
from pathlib import Path
if not Path('content.joblib').is_file():
    st.info('URL checks are available. For email screening, follow the dataset setup in README.md and run python train.py.')
mode=st.radio('Input',['Paste email','EML file','URL'],horizontal=True)
if mode=='EML file': data=st.file_uploader('Original message',type='eml')
elif mode=='URL': data=st.text_input('Link')
else: data=st.text_area('Message including optional headers',height=240)
online=st.checkbox('Allow DNS and RDAP queries for sender and signing domains',disabled=mode=='URL')
if st.button('Analyze',type='primary') and data:
    if mode!='URL' and not Path('content.joblib').is_file():
        st.stop()
    try:
        if mode=='URL': r=scan(url=data)
        else:
            raw=data.getvalue() if mode=='EML file' else data.encode()
            if len(raw)>5000000: raise ValueError('Maximum 5 MB')
            r=scan(raw,online=online)
        st.metric(r['verdict'],str(r['score'])+' / 100')
        st.progress(r['score'])
        st.write(r['advice'])
        st.caption(f"Available evidence weight {r['coverage']}% · {r['links']} links")
        st.json(r['scores'])
        for line in r['findings']: st.text(line)
        if r['checks']: st.json(r['checks'])
    except Exception as e: st.error('Analysis unavailable. Check input and trained model. '+type(e).__name__)


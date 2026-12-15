"""GameTox: local, human-in-the-loop moderation demo. streamlit run app.py"""
from pathlib import Path
import pandas as pd
import streamlit as st
from src.predict import MODES,load_model,classify
from src.features import normalize
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='GameTox // Arcade moderation',page_icon='🎮',layout='wide')
st.markdown('''<style>
.stApp {background: #10151c; color: #e2e8f0;}
[data-testid="stSidebar"] {background:#19232b; border-right:3px solid #8ff0a4;}
[data-testid="stMetric"] {border:2px solid #51616c; background:#17232b; padding:12px; border-radius:0;}
[data-testid="stMetricValue"] {color:#8ff0a4; font-family:monospace;}
.arcade {background:#17232b; border:3px solid #8ff0a4; box-shadow:5px 5px #354a4c; padding:20px; margin-bottom:18px;}
.arcade h1 {font-family:monospace; font-size:2.3rem; color:#8ff0a4; letter-spacing:0.10em; margin:0;}
.arcade p {font-family:monospace; color:#b4c8cf; margin:0;}
.stButton button,.stDownloadButton button {border:2px solid #8ff0a4; border-radius:0; font-family:monospace;}
</style><div class="arcade"><p>◈ &nbsp; ARCADE CONTROL / 199X &nbsp; ◈</p><h1>GAMETOX</h1><p>PLAYER CHAT MODERATION // RESEARCH PROTOTYPE</p></div>''',unsafe_allow_html=True)
st.caption('Simulated chat moderation · No live game integration · Human review only · Numeric dataset classes; display meanings provisional.')
labels={0:'0 / Clean',1:'1 / Review',2:'2 / High concern'}
@st.cache_resource
def cached_model(name):return load_model(name)
mode=st.sidebar.selectbox('MODEL SLOT',list(MODES),index=list(MODES).index('Dual normalization'))
st.sidebar.caption('Standard: original Extra Trees. Lightweight: logistic regression. Other slots compare experimental approaches.')
try:model=cached_model(mode)
except Exception as exc:
    st.error('Could not load the local model. Use the pinned requirements or run python -m src.train.');st.code(str(exc));st.stop()
if 'history' not in st.session_state:st.session_state.history=[]
if st.sidebar.button('RESET SESSION'):st.session_state.history=[];st.rerun()
if 'message' not in st.session_state:st.session_state.message=''
def sample(text):st.session_state.message=text
live,batch,bench,about=st.tabs(['01  LIVE CHAT','02  BATCH SCAN','03  BENCHMARK','04  HOW IT WORKS'])
with live:
    history=st.session_state.history
    cols=st.columns(4)
    for col,title,value in zip(cols,['SCANNED','CLASS 0','CLASS 1','CLASS 2'],[len(history)]+[sum(r['class']==i for r in history) for i in range(3)]):col.metric(title,value)
    left,right=st.columns([1,1])
    with left:
        st.subheader('Insert message')
        a,b,c=st.columns(3)
        a.button('GG',on_click=sample,args=('gg well played team',))
        b.button('FRUSTRATION',on_click=sample,args=('why are you throwing this game',))
        c.button('OBFUSCATED',on_click=sample,args=('y0u are a n00b',))
        with st.form('scan'):
            message=st.text_area('Player chat',key='message',max_chars=1000)
            run=st.form_submit_button('SCAN MESSAGE',use_container_width=True)
        if run:
            if not message.strip():st.warning('Enter a message.')
            else:
                result,elapsed=classify(model,[message]);row=result.iloc[0].to_dict();row.update(model=mode,latency_ms=elapsed);history.insert(0,row);st.session_state.history=history;st.rerun()
        if history:
            row=history[0];st.markdown('### Last prediction');st.write(labels[row['class']]);st.metric('Uncalibrated model score',f"{row['score']:.1%}");st.caption(f"{row['model']} · {row['latency_ms']:.2f} ms · probability output is not a verified confidence guarantee")
            st.bar_chart(pd.DataFrame({'score':[row[f'p{i}'] for i in range(3)]},index=[f'Class {i}' for i in range(3)]))
            st.caption('Normalization preview (used only by Dual normalization)');st.code(normalize(row['message']),language=None)
    with right:
        st.subheader('Session log')
        for row in history[:12]:
            with st.container(border=True):
                st.caption(f"{labels[row['class']]} · {row['model']}");st.text(row['message']);st.caption(f"Score {row['score']:.1%} · review suggested, no automatic action")
        if not history:st.info('No messages yet. Insert a chat message to begin.')
        if history:st.download_button('EXPORT SESSION CSV',pd.DataFrame(history).to_csv(index=False),'gametox_session.csv','text/csv')
with batch:
    st.subheader('Scan a chat log');st.caption('Upload CSV with a message column. Maximum 5,000 rows. Data stays in the running app session; avoid sensitive chat logs.')
    upload=st.file_uploader('Chat CSV',type=['csv'])
    if upload is not None:
        try:
            df=pd.read_csv(upload,keep_default_na=False)
            if 'message' not in df:raise ValueError('CSV must contain a message column.')
            if len(df)>5000:raise ValueError('Maximum 5,000 rows.')
            df=df[df.message.astype(str).str.strip().ne('')]
            if len(df)==0:raise ValueError('No nonblank messages.')
            if df.message.astype(str).str.len().max()>1000:raise ValueError('Each message must be at most 1,000 characters.')
            result,elapsed=classify(model,df.message.tolist());st.caption(f'{len(result)} messages · {elapsed:.1f} ms total model probability inference');st.bar_chart(result['class'].value_counts().reindex(range(3),fill_value=0));st.dataframe(result,hide_index=True);st.download_button('EXPORT SCAN',result.to_csv(index=False),'gametox_batch.csv','text/csv')
        except Exception as exc:st.error(str(exc))
with bench:
    st.subheader('Development benchmark')
    st.warning('All evaluation splits were previously examined during development. These are not independent final-test results.')
    try:
        ev=pd.read_csv(ROOT/'results/evaluation.csv');rob=pd.read_csv(ROOT/'results/robustness.csv');cv=pd.read_csv(ROOT/'results/cv_summary.csv');lat=pd.read_csv(ROOT/'results/latency.csv')
        split=st.selectbox('Evaluation split',['validation','external_development','original_test_development','train']);view=ev[ev.split==split].set_index('model');st.bar_chart(view[['accuracy','macro_f1']]);st.dataframe(view.round(4));st.subheader('Text distortion stress test');r=rob[rob.split==('validation' if split=='train' else split)];st.bar_chart(r.pivot(index='distortion',columns='model',values='distorted_f1'));st.dataframe(r.round(4),hide_index=True);st.subheader('Three-fold cross-validation');st.dataframe(cv.round(4),hide_index=True);st.subheader('Runtime benchmark (training environment)');st.dataframe(lat.round(3),hide_index=True)
    except FileNotFoundError:st.info('Run python -m src.train to generate benchmark files.')
with about:
    st.subheader('Pipeline');st.code('Chat text → Character TF-IDF → Chi-square feature selection → Classifier → Human review',language=None)
    st.write('Dual normalization concatenates character TF-IDF from original and rule-normalized text. Robust augmentation learns from altered training messages. The lightweight model uses logistic regression.')
    st.write('Limitations: small dataset, unverified exact annotation policies, minority-class misses, uncalibrated probabilities, possible near-duplicate leakage, synthetic distortions and no fresh independent test. Not a production moderation tool.')

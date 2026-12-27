import io
import pandas as pd
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="تحليل التعليقات", page_icon="💬")
st.markdown("""<style>
.stApp {direction: rtl; text-align: right;}
</style>""", unsafe_allow_html=True)

st.title("💬 تحليل تعليقات العملاء")

@st.cache_resource
def load_model():
    return pipeline("text-classification",
                    model="theg4br/eg-bert-sentiment")
template = io.BytesIO()
pd.DataFrame(columns=["التعليق"]).to_excel(template, index=False)
st.download_button("📄 نزّل ملف النموذج", template.getvalue(), "النموذج.xlsx")

file = st.file_uploader("ارفع ملف فيه عمود اسمه: التعليق", type=["xlsx", "csv"])

if file:
    df = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
    if "التعليق" not in df.columns:
        st.error("الملف لازم يكون فيه عمود اسمه: التعليق")
        st.stop()
    df = df.dropna(subset=["التعليق"])
    if df.empty:
        st.error("مفيش تعليقات في الملف")
        st.stop()

    with st.spinner("جاري التحليل..."):
        results = load_model()(df["التعليق"].astype(str).tolist(),
                               truncation=True, max_length=512, batch_size=16)

    names = {"positive": "إيجابي", "negative": "سلبي", "neutral": "محايد"}
    df["التصنيف"] = [names.get(r["label"], r["label"]) for r in results]
    df["الثقة"] = [f"{r['score']:.0%}" for r in results]
    df.loc[df["التعليق"].astype(str).str.contains("؟", regex=False), "التصنيف"] = "محايد"
    df["مراجعة"] = ["راجعه" if r["score"] < 0.7 else "" for r in results]
    
    counts = df["التصنيف"].value_counts()
    for col, name in zip(st.columns(3), names.values()):
        col.metric(name, int(counts.get(name, 0)))

    st.dataframe(df, hide_index=True)
    st.bar_chart(counts)

    out = io.BytesIO()
    df.to_excel(out, index=False)
    st.download_button("نزّل النتيجة", out.getvalue(), "النتيجة.xlsx")
    

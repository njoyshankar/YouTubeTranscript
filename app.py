from dotenv import load_dotenv
load_dotenv()

import re
from typing import List

import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter


# -----------------------------
# CONFIG
# -----------------------------

st.set_page_config(page_title="YouTube Summarizer", layout="wide")

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
)


# -----------------------------
# HELPERS
# -----------------------------

def extract_video_id(url: str) -> str:
    patterns = [
        r"v=([\w-]+)",
        r"youtu\.be/([\w-]+)",
        r"youtube\.com/embed/([\w-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError("Invalid YouTube URL")


@st.cache_data(show_spinner=False)
def get_transcript(url: str) -> str:
    video_id = extract_video_id(url)

    try:
        ytt_api = YouTubeTranscriptApi()

        # ✅ Try multiple languages
        transcript = ytt_api.fetch(video_id, languages=["en", "hi", "ta", "es", "fr"])

        text = " ".join([t.text for t in transcript])
        return text

    except TranscriptsDisabled:
        raise Exception("❌ This video has captions disabled.")
    except NoTranscriptFound:
        raise Exception("❌ No transcript found in available languages.")
    except Exception as e:
        raise Exception(f"Transcript error: {str(e)}")


@st.cache_data(show_spinner=False)
def split_text(text: str) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
    )
    return splitter.split_text(text)


@st.cache_data(show_spinner=False)
def summarize_text(text: str) -> str:
    chunks = split_text(text)

    map_prompt = PromptTemplate.from_template(
        "Summarize the following text into concise bullet points:\n{text}"
    )

    map_chain = map_prompt | llm

    summaries = []
    for chunk in chunks:
        res = map_chain.invoke({"text": chunk})
        summaries.append(res.content)

    combined = "\n".join(summaries)

    reduce_prompt = PromptTemplate.from_template(
        """
        Convert the following into structured notes with:
        - Headings
        - Bullet points
        - Key takeaways

        {text}
        """
    )

    reduce_chain = reduce_prompt | llm
    final = reduce_chain.invoke({"text": combined})

    return final.content


@st.cache_data(show_spinner=False)
def translate_text(text: str, language: str) -> str:
    prompt = PromptTemplate.from_template(
        """
        Translate the following text into {language}.
        Preserve formatting.

        {text}
        """
    )

    chain = prompt | llm
    result = chain.invoke({"text": text, "language": language})

    return result.content


# -----------------------------
# UI
# -----------------------------

st.title("🎥 YouTube Video Summarizer & Translator")

url = st.text_input("Enter YouTube URL")

language = st.selectbox(
    "Select Output Language",
    ["English", "Tamil", "Hindi", "Spanish", "French", "German", "Chinese"],
)

process = st.button("Process Video")


# -----------------------------
# MAIN
# -----------------------------

if process:
    if not url:
        st.error("Please enter a YouTube URL")
        st.stop()

    try:
        with st.spinner("📥 Fetching transcript..."):
            transcript = get_transcript(url)

        with st.spinner("🧠 Summarizing..."):
            summary = summarize_text(transcript)

        with st.spinner("🌍 Translating..."):
            translated = translate_text(summary, language)

        st.success("✅ Done!")

        with st.expander("📜 Transcript"):
            st.write(transcript)

        st.subheader("🧠 Summary")
        st.markdown(summary)

        st.subheader(f"🌍 Translated ({language})")
        st.markdown(translated)

    except Exception as e:
        st.error(str(e))
        st.info("👉 Try another video with captions (CC) enabled.")
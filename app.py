import io
import json
import re
import streamlit as st
from pypdf import PdfReader
from gtts import gTTS
from google import genai

# --- PAGE SETUP ---
st.set_page_config(
    page_title="ApnaMadhyam AI",
    page_icon="📚",
    layout="wide"
)

# Built-in sample engineering notes for instant 1-click demos
SAMPLE_NOTES = """
Unit 1: Stress, Strain, and Hooke's Law (Fundamentals of Mechanical Engineering)
1. Stress (sigma): When an external deforming force acts on a body, an internal resisting force is developed per unit cross-sectional area. Formula: sigma = P / A, where P is applied load (Newtons) and A is cross-sectional area (m^2). SI unit is Pascal (N/m^2) or MPa.
2. Strain (epsilon): The ratio of change in dimension to the original dimension of the body. For linear strain, epsilon = delta_L / L. Strain is a dimensionless quantity (no units).
3. Hooke's Law: Within the elastic limit, stress is directly proportional to strain. That is, sigma = E * epsilon, where E is Young's Modulus (Modulus of Elasticity), representing the stiffness of the material.
4. Elongation of a uniform bar under axial load: Since sigma = P/A and epsilon = delta_L/L, substituting into Hooke's Law gives delta_L = (P * L) / (A * E).
5. Factor of Safety (FOS): Defined as the ratio of Ultimate Stress (or Yield Stress for ductile materials) to Working Stress. FOS = Ultimate Stress / Working Stress. It ensures engineering structures like bridges and EV chassis remain safe under unexpected loads.
"""

# --- SIDEBAR ---
with st.sidebar:
    st.title("📚 ApnaMadhyam AI")
    st.caption("AI Vernacular Study & Exam Companion | Innovate UP 2026")
    st.divider()

    # Read API key safely from Streamlit Secrets, or allow manual entry
    api_key = st.secrets.get("GEMINI_API_KEY", "")
    if not api_key:
        api_key = st.text_input(
            "Enter Gemini API Key",
            type="password",
            help="Paste your key from Google AI Studio"
        )

    language = st.selectbox(
        "Choose Learning Language",
        [
            "Hinglish (Simple Hindi + English Technical Terms)",
            "Pure Hindi (सरल हिन्दी)",
            "Simple English (Exam-Focused)"
        ]
    )

    st.divider()
    st.markdown("**Tech Stack (MVP):**")
    st.markdown("- Grounded RAG PDF Pipeline\n- Adaptive Exam Quiz Engine\n- Vernacular Audio Revision Notes")

# --- HELPER FUNCTIONS ---
def get_client():
    if not api_key:
        st.error("Please add your GEMINI_API_KEY in Streamlit Secrets or paste it in the sidebar.")
        st.stop()
    return genai.Client(api_key=api_key)

def call_ai(prompt: str) -> str:
    client = get_client()
    # Try Gemini 3.8 Flash first, fallback to Gemini 3.5 Flash-Lite
    for model_name in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return response.text
        except Exception as e:
            last_error = e
    raise RuntimeError(f"AI request failed: {last_error}")

def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages_text = []
    for i, page in enumerate(reader.pages[:15]):  # Limit to first 15 pages for speed
        text = page.extract_text()
        if text:
            pages_text.append(f"--- Page {i+1} ---\n{text}")
    return "\n\n".join(pages_text)

def make_audio(text: str, lang_choice: str) -> bytes:
    # Remove markdown formatting so TTS reads cleanly
    clean_text = re.sub(r"[#*_`>\[\]\(\)]", " ", text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    # Keep audio crisp and fast (~1200 chars)
    clean_text = clean_text[:1200]
    tts_lang = "hi" if ("Hindi" in lang_choice or "Hinglish" in lang_choice) else "en"
    audio_fp = io.BytesIO()
    tts = gTTS(text=clean_text, lang=tts_lang, tld="co.in", slow=False)
    tts.write_to_fp(audio_fp)
    return audio_fp.getvalue()

# --- MAIN HEADER ---
st.title("🎓 ApnaMadhyam AI")
st.subheader("Convert complex engineering & school PDFs into Vernacular Notes, Audio Revision & Adaptive Quizzes")

# --- DOCUMENT INPUT ---
col1, col2 = st.columns([2, 1])
with col1:
    uploaded_pdf = st.file_uploader("Upload Textbook Chapter, Class Notes, or Syllabus PDF", type=["pdf"])
with col2:
    st.write("")
    st.write("")
    use_sample = st.checkbox("Use Built-in AKTU Sample Notes (Demo Mode)", value=(uploaded_pdf is None))

context_text = ""
if uploaded_pdf is not None:
    with st.spinner("Reading your PDF..."):
        context_text = extract_pdf_text(uploaded_pdf)
    st.success(f"Loaded PDF successfully ({len(context_text)} characters extracted).")
elif use_sample:
    context_text = SAMPLE_NOTES
    with st.expander("Preview Built-in Sample Notes (Hooke's Law & Stress-Strain)"):
        st.text(SAMPLE_NOTES)

if not context_text.strip():
    st.info("Upload a PDF above or check 'Use Built-in AKTU Sample Notes' to start.")
    st.stop()

# Keep context within safe fast token bounds for demo
trimmed_context = context_text[:15000]

# --- FEATURE TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📖 Vernacular Notes",
    "🎧 Audio Revision",
    "📝 Adaptive Exam Quiz",
    "💬 Ask a Doubt (RAG)"
])

# TAB 1: VERNACULAR SUMMARY
with tab1:
    st.markdown("### Simplified Concept Notes + Exam Answer Format")
    if st.button("Generate Simplified Notes", type="primary", use_container_width=True):
        prompt = f"""
        You are ApnaMadhyam AI, a friendly tutor for engineering and school students in Tier-2 and Tier-3 towns in India.
        Strictly use ONLY the study material provided below. Do not add unrelated facts.
        
        Target Language: {language}
        Important Rule: Always keep key scientific/engineering terms and formulas in English (e.g., Stress, Strain, Young's Modulus, Hooke's Law) so students can write accurate university exam answers, while explaining concepts clearly in the target language.
        
        Format your response with:
        1. **Easy Concept Breakdown** (with a relatable everyday Indian example)
        2. **Important Formulas & Keywords**
        3. **5-Mark Exam Answer Points** (crisp bullet points ready to write in exams)
        
        Study Material:
        {trimmed_context}
        """
        with st.spinner("Creating your vernacular study notes..."):
            st.session_state["notes_output"] = call_ai(prompt)

    if "notes_output" in st.session_state:
        st.markdown(st.session_state["notes_output"])

# TAB 2: AUDIO REVISION NOTES
with tab2:
    st.markdown("### Low-Bandwidth Audio Revision Note")
    st.caption("Listen while commuting or revising before exams—works smoothly on mobile data.")
    if st.button("Generate Audio Script & MP3", type="primary", use_container_width=True):
        script_prompt = f"""
        You are an encouraging Indian tutor recording a 45-second voice note for a student revising right before an exam.
        Based ONLY on the material below, write a short, conversational spoken revision script (around 120-160 words) in {language}.
        Avoid bullet symbols, equations with slashes, or markdown—write how a teacher actually speaks aloud (for example, write 'sigma equals P upon A' instead of 'sigma = P/A').
        
        Study Material:
        {trimmed_context}
        """
        with st.spinner("Writing spoken revision script and generating audio..."):
            script = call_ai(script_prompt)
            audio_bytes = make_audio(script, language)
            st.session_state["audio_script"] = script
            st.session_state["audio_bytes"] = audio_bytes

    if "audio_bytes" in st.session_state:
        st.audio(st.session_state["audio_bytes"], format="audio/mp3")
        st.download_button(
            label="⬇️ Download MP3 for Offline Revision",
            data=st.session_state["audio_bytes"],
            file_name="apnamadhyam_revision_note.mp3",
            mime="audio/mp3"
        )
        with st.expander("Read Audio Transcript"):
            st.write(st.session_state["audio_script"])

# TAB 3: ADAPTIVE QUIZ
with tab3:
    st.markdown("### Adaptive 1-Mark MCQ & 5-Mark Exam Practice")
    if st.button("Generate Practice Quiz", type="primary", use_container_width=True):
        quiz_prompt = f"""
        Create a practice quiz strictly from the study material below for an Indian student.
        Return ONLY valid JSON (no markdown fences, no extra commentary) matching this exact structure:
        {{
          "mcqs": [
            {{
              "question": "Question text in English",
              "options": ["Option A", "Option B", "Option C", "Option D"],
              "correct_index": 0,
              "explanation": "Simple explanation in {language} of why this answer is right"
            }}
          ],
          "five_mark_question": "One likely 5-mark university exam question based on the text",
          "model_hint": "Key points to include in the 5-mark answer in {language}"
        }}
        Generate exactly 3 MCQs in the "mcqs" list.
        
        Study Material:
        {trimmed_context}
        """
        with st.spinner("Building your exam-pattern quiz..."):
            raw = call_ai(quiz_prompt).strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
            try:
                st.session_state["quiz_data"] = json.loads(raw)
                st.session_state["quiz_submitted"] = False
            except Exception:
                st.error("Could not format quiz automatically. Click 'Generate Practice Quiz' again.")

    if "quiz_data" in st.session_state:
        quiz = st.session_state["quiz_data"]
        user_answers = []
        for idx, q in enumerate(quiz.get("mcqs", [])):
            st.markdown(f"**Q{idx+1}. {q['question']}**")
            choice = st.radio(
                f"Select answer for Q{idx+1}:",
                q["options"],
                index=None,
                key=f"quiz_q_{idx}",
                label_visibility="collapsed"
            )
            user_answers.append(choice)
            st.write("")

        if st.button("Check Answers & Get Adaptive Feedback"):
            st.session_state["quiz_submitted"] = True

        if st.session_state.get("quiz_submitted"):
            score = 0
            weak_topics = []
            for idx, q in enumerate(quiz.get("mcqs", [])):
                correct_opt = q["options"][q["correct_index"]]
                if user_answers[idx] == correct_opt:
                    score += 1
                    st.success(f"Q{idx+1}: Correct! ({correct_opt})")
                else:
                    weak_topics.append(q["question"])
                    st.error(f"Q{idx+1}: Incorrect. Correct answer is **{correct_opt}**")
                    st.info(f"💡 Easy Explanation: {q['explanation']}")

            st.metric("Your Quiz Score", f"{score} / {len(quiz.get('mcqs', []))}")

            if weak_topics:
                with st.spinner("Generating adaptive revision tip for your weak area..."):
                    remedial_prompt = f"""
                    The student got these quiz questions wrong: {weak_topics}.
                    Give a short, encouraging 3-line remedial trick in {language} so they never forget this concept in the exam.
                    Base it strictly on: {trimmed_context}
                    """
                    st.warning("🎯 **Adaptive Focus Tip:**\n\n" + call_ai(remedial_prompt))

        st.divider()
        st.markdown(f"**✍️ Expected 5-Mark Exam Question:** {quiz.get('five_mark_question', '')}")
        with st.expander("View Key Points to Score Full Marks"):
            st.write(quiz.get("model_hint", ""))

# TAB 4: RAG DOUBT SOLVER
with tab4:
    st.markdown("### Ask Any Doubt From Your Uploaded Material")
    doubt = st.text_input("Type your question (in English, Hindi, or Hinglish):", placeholder="e.g., Factor of safety kya hota hai aur exam me kaise likhein?")
    if st.button("Get Grounded Answer", type="primary") and doubt:
        rag_prompt = f"""
        Answer the student's question in {language} strictly using the study material below.
        If the answer is not present in the material, politely say it is outside the uploaded notes.
        Keep technical terms in English.
        
        Study Material:
        {trimmed_context}
        
        Student Question: {doubt}
        """
        with st.spinner("Finding exact answer in your notes..."):
            st.markdown(call_ai(rag_prompt))

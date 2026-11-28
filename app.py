import asyncio
import concurrent.futures
import io
import json
import re
import streamlit as st
from pypdf import PdfReader, PdfWriter
import edge_tts
from gtts import gTTS
from google import genai
from google.genai import types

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
            "Pure Hindi",
            "Simple English (Exam-Focused)"
        ]
    )

    st.divider()
    st.markdown("**Upgraded Capabilities:**")
    st.markdown(
        "- Multimodal Vision OCR (Reads Scanned Notes, Handwriting & Diagrams)\n"
        "- Lecture-wise Page Slicer for 100+ Page PDFs\n"
        "- Natural Indian Neural Voice Audio Notes\n"
        "- Grounded RAG Doubt Solver & Adaptive Quiz"
    )

# --- HELPER FUNCTIONS ---
def get_client():
    if not api_key:
        st.error("Please add your GEMINI_API_KEY in Streamlit Secrets or paste it in the sidebar.")
        st.stop()
    return genai.Client(api_key=api_key)

def call_ai(contents) -> str:
    client = get_client()
    last_error = None
    for model_name in ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"]:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
            )
            if response.text:
                return response.text
        except Exception as e:
            last_error = e
    raise RuntimeError(f"AI request failed: {last_error}")

def extract_text_pypdf(pdf_bytes: bytes, start_page: int, end_page: int):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = []
    meaningful_chars = 0
    for idx in range(start_page - 1, end_page):
        raw = reader.pages[idx].extract_text() or ""
        cleaned_check = re.sub(r"gateway\s*classes|gw", "", raw, flags=re.IGNORECASE)
        cleaned_check = re.sub(r"\s+", "", cleaned_check)
        meaningful_chars += len(cleaned_check)
        if raw.strip():
            pages_text.append(f"--- Page {idx + 1} ---\n{raw.strip()}")
    return "\n\n".join(pages_text), meaningful_chars

def slice_pdf_bytes(pdf_bytes: bytes, start_page: int, end_page: int) -> bytes:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    writer = PdfWriter()
    for idx in range(start_page - 1, end_page):
        writer.add_page(reader.pages[idx])
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()

def extract_with_vision(pdf_bytes: bytes, start_page: int, end_page: int) -> str:
    sub_pdf = slice_pdf_bytes(pdf_bytes, start_page, end_page)
    if len(sub_pdf) > 18 * 1024 * 1024:
        st.error("Selected pages are too large (>18 MB). Please select fewer pages (e.g., 5–8 pages at a time).")
        st.stop()

    ocr_prompt = (
        f"You are reading study notes from Pages {start_page} to {end_page} of an uploaded PDF. "
        "Carefully transcribe ALL educational content: headings, bullet points, definitions, "
        "formulas, equations, tables, and solved numericals. Also briefly describe any circuit diagrams, "
        "graphs, or labeled figures so a student can understand them from text. "
        "Ignore watermarks, coaching logos (like 'Gateway Classes'), and promotional end slides. "
        "Organize clearly by page number."
    )
    pdf_part = types.Part.from_bytes(data=sub_pdf, mime_type="application/pdf")
    return call_ai([pdf_part, ocr_prompt])

async def _edge_tts_bytes(text: str, voice: str, rate: str) -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    audio_data = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_data += chunk["data"]
    return audio_data

def make_audio(text: str, voice_gender: str, speed_rate: str, lang_choice: str):
    clean_text = re.sub(r"[#*_`>\[\]\(\)]", " ", text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()[:1800]

    is_english = "Simple English" in lang_choice
    if is_english:
        voice = "en-IN-PrabhatNeural" if voice_gender == "Male" else "en-IN-NeerjaNeural"
    else:
        voice = "hi-IN-MadhurNeural" if voice_gender == "Male" else "hi-IN-SwaraNeural"

    # Primary: Natural Indian Neural Voice (edge-tts)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            audio_bytes = pool.submit(
                asyncio.run,
                _edge_tts_bytes(clean_text, voice, speed_rate)
            ).result(timeout=30)
        if audio_bytes:
            return audio_bytes, f"Neural Voice ({voice})"
    except Exception:
        pass

    # Fallback: gTTS so demo never crashes
    tts_lang = "en" if is_english else "hi"
    audio_fp = io.BytesIO()
    tts = gTTS(text=clean_text, lang=tts_lang, tld="co.in", slow=False)
    tts.write_to_fp(audio_fp)
    return audio_fp.getvalue(), "Standard Fallback Voice"

def clear_generated_outputs():
    for key in ["notes_output", "audio_script", "audio_bytes", "audio_engine", "quiz_data", "quiz_submitted"]:
        st.session_state.pop(key, None)

# --- MAIN HEADER ---
st.title("🎓 ApnaMadhyam AI")
st.subheader("Convert complex, scanned & handwritten PDFs into Vernacular Notes, Audio Revision & Adaptive Quizzes")

# --- DOCUMENT INPUT ---
col1, col2 = st.columns([2, 1])
with col1:
    uploaded_pdf = st.file_uploader(
        "Upload Textbook Chapter, Handwritten Notes, or Coaching Slides (PDF)",
        type=["pdf"]
    )
with col2:
    st.write("")
    st.write("")
    use_sample = st.checkbox(
        "Use Built-in AKTU Sample Notes (Demo Mode)",
        value=(uploaded_pdf is None)
    )

context_text = ""

if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)

    st.info(f"📄 **{uploaded_pdf.name}** detected — **{total_pages} total pages**. Select a lecture/topic range (up to 15 pages at once) to study.")

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        start_page = st.number_input("Start Page", min_value=1, max_value=total_pages, value=1, step=1)
    with c2:
        end_page = st.number_input("End Page", min_value=1, max_value=total_pages, value=min(10, total_pages), step=1)
    with c3:
        st.write("")
        force_vision = st.checkbox(
            "Force AI Vision Mode (Best for diagrams, circuits & handwriting)",
            value=False
        )

    valid_range = True
    if end_page < start_page:
        st.warning("End Page must be greater than or equal to Start Page.")
        valid_range = False
    elif (end_page - start_page + 1) > 15:
        st.warning("Please select up to 15 pages at a time (about 1 lecture) for fast and accurate reading.")
        valid_range = False

    selection_id = f"{uploaded_pdf.name}_{len(pdf_bytes)}_{start_page}_{end_page}_{force_vision}"

    if valid_range and st.button(f"📖 Read Pages {start_page} to {end_page}", type="primary"):
        clear_generated_outputs()
        num_selected = end_page - start_page + 1
        with st.spinner(f"Analyzing pages {start_page}–{end_page}..."):
            text_out, meaningful_chars = extract_text_pypdf(pdf_bytes, start_page, end_page)

            if force_vision or meaningful_chars < (num_selected * 120):
                st.toast("Image/Scanned slides detected — switching to AI Vision OCR!", icon="👁️")
                extracted = extract_with_vision(pdf_bytes, start_page, end_page)
                mode_used = "Multimodal AI Vision OCR (Scanned/Image Slides)"
            else:
                extracted = text_out
                mode_used = "Fast Text Extraction"

            st.session_state["loaded_id"] = selection_id
            st.session_state["loaded_context"] = extracted
            st.session_state["loaded_meta"] = f"{uploaded_pdf.name} | Pages {start_page}–{end_page} | {mode_used}"

    if st.session_state.get("loaded_context") and st.session_state.get("loaded_id", "").startswith(uploaded_pdf.name):
        context_text = st.session_state["loaded_context"]
        st.success(f"✅ Ready: {st.session_state['loaded_meta']} ({len(context_text):,} characters read)")
        with st.expander("Preview Extracted Study Content"):
            st.text(context_text[:4000] + ("\n\n...[truncated preview]" if len(context_text) > 4000 else ""))
    else:
        st.info("👆 Click **Read Pages** above to extract your selected lecture pages.")
        st.stop()

elif use_sample:
    context_text = SAMPLE_NOTES
    with st.expander("Preview Built-in Sample Notes (Hooke's Law & Stress-Strain)"):
        st.text(SAMPLE_NOTES)

if not context_text.strip():
    st.info("Upload a PDF above or check 'Use Built-in AKTU Sample Notes' to start.")
    st.stop()

trimmed_context = context_text[:30000]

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
        Important Rule: Always keep key scientific/engineering terms, definitions, and formulas in English so students can write accurate university exam answers, while explaining concepts clearly in the target language.

        Format your response with:
        1. **Easy Concept Breakdown** (with relatable everyday Indian examples)
        2. **Important Formulas, Values & Keywords**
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
    st.caption("Natural Indian Neural Voice—listen while commuting or revising right before exams.")

    ac1, ac2 = st.columns(2)
    with ac1:
        voice_gender = st.selectbox(
            "Select Tutor Voice",
            ["Male", "Female"],
            index=0,
            help="Indian Neural voices (Madhur / Swara for Hindi-Hinglish, Prabhat / Neerja for English)"
        )
    with ac2:
        speed_label = st.selectbox(
            "Speaking Speed",
            ["Normal (1.0x)", "Crisp & Natural (1.15x)", "Fast Revision (1.25x)"],
            index=1
        )

    speed_map = {
        "Normal (1.0x)": "+0%",
        "Crisp & Natural (1.15x)": "+15%",
        "Fast Revision (1.25x)": "+25%"
    }

    if st.button("Generate Audio Script & MP3", type="primary", use_container_width=True):
        if "Simple English" in language:
            script_style = "Write in clear, natural, energetic Indian English."
        else:
            script_style = (
                "Write in natural spoken Hinglish/Hindi like a friendly Indian college senior or teacher. "
                "CRITICAL FOR NATURAL PRONUNCIATION: Write all Hindi words in Devanagari script, "
                "and keep technical engineering terms (like Semiconductor, PN Junction, Band Gap, Voltage) in English letters. "
                "Do NOT write Hindi words in Roman/English spelling."
            )

        script_prompt = f"""
        You are an energetic, friendly Indian tutor recording a 45-second voice revision note for a student right before an exam.
        Based ONLY on the study material below, write a smooth, conversational spoken script (around 130-170 words).
        {script_style}
        Avoid bullet points, symbols, slashes, or markdown. Write formulas the way a teacher speaks them aloud (e.g., 'V equals I into R').

        Study Material:
        {trimmed_context}
        """
        with st.spinner("Generating natural Indian teacher audio..."):
            script = call_ai(script_prompt)
            audio_bytes, engine_used = make_audio(
                script,
                voice_gender=voice_gender,
                speed_rate=speed_map[speed_label],
                lang_choice=language
            )
            st.session_state["audio_script"] = script
            st.session_state["audio_bytes"] = audio_bytes
            st.session_state["audio_engine"] = engine_used

    if "audio_bytes" in st.session_state:
        st.caption(f"🔊 Voice Engine: {st.session_state.get('audio_engine', '')}")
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
    doubt = st.text_input(
        "Type your question (in English, Hindi, or Hinglish):",
        placeholder="e.g., Zener breakdown aur Avalanche breakdown me kya difference hai?"
    )
    if st.button("Get Grounded Answer", type="primary") and doubt:
        rag_prompt = f"""
        Answer the student's question in {language} strictly using the study material below.
        If the answer is not present in the material, politely say it is outside the selected pages.
        Keep technical terms in English.

        Study Material:
        {trimmed_context}

        Student Question: {doubt}
        """
        with st.spinner("Finding exact answer in your notes..."):
            st.markdown(call_ai(rag_prompt))

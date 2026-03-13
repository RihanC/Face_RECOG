"""
app.py — Face Recognition Patient History System
Main Streamlit Application
"""

import cv2
import streamlit as st
import numpy as np
from datetime import datetime

import database as db
import face_utils as fu

# ─── Page configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Face Recognition Patient History System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 40%, #0f2133 100%);
    min-height: 100vh;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #0a0e1a 100%);
    border-right: 1px solid #1e3a5f;
}
section[data-testid="stSidebar"] * { color: #e0eaf5 !important; }

/* Cards */
.card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(0,180,255,0.15);
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0;
    backdrop-filter: blur(12px);
}

/* Patient info banner */
.patient-banner {
    background: linear-gradient(135deg, #0d3b6e 0%, #1a5276 100%);
    border: 1px solid #2196F3;
    border-radius: 16px;
    padding: 20px 28px;
    margin-bottom: 16px;
}
.patient-banner h2 { color: #64d1ff; margin: 0 0 4px 0; font-size: 1.6em; }
.patient-banner p  { color: #a0cbe8; margin: 2px 0; font-size: 0.95em; }

/* Success / warning / info boxes */
.success-box {
    background: rgba(39,174,96,0.15);
    border: 1px solid #27ae60;
    border-radius: 12px;
    padding: 16px;
    color: #a8f0c6;
    text-align: center;
    font-size: 1.1em;
    font-weight: 600;
}
.warning-box {
    background: rgba(230,126,34,0.15);
    border: 1px solid #e67e22;
    border-radius: 12px;
    padding: 16px;
    color: #f5cba7;
    text-align: center;
    font-size: 1.05em;
}

/* Prescription card */
.rx-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(0,180,255,0.12);
    border-left: 4px solid #2196F3;
    border-radius: 12px;
    padding: 18px 22px;
    margin: 10px 0;
}
.rx-date  { color: #64d1ff; font-size: 0.82em; font-weight: 600; }
.rx-disease { color: #ffffff; font-size: 1.05em; font-weight: 600; margin: 4px 0; }
.rx-label { color: #7fb3d3; font-size: 0.8em; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
.rx-value { color: #d0e8f5; font-size: 0.92em; margin-bottom: 8px; }

/* Metric cards */
.metric-box {
    background: rgba(33,150,243,0.1);
    border: 1px solid rgba(33,150,243,0.25);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}
.metric-box .num  { font-size: 2em; font-weight: 700; color: #64d1ff; }
.metric-box .lbl  { font-size: 0.8em; color: #7fb3d3; text-transform: uppercase; letter-spacing: 0.5px; }

/* Buttons */
div.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s ease !important;
}
div.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(33,150,243,0.35) !important;
}

/* Table */
.stDataFrame { border-radius: 12px; overflow: hidden; }

/* Section headers */
.section-header {
    color: #64d1ff;
    font-size: 0.75em;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin: 24px 0 12px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid rgba(100,209,255,0.2);
}

h1, h2, h3 { color: #e0eaf5 !important; }
label, .stTextInput label, .stSelectbox label, .stNumberInput label,
.stTextArea label { color: #a0cbe8 !important; font-size: 0.9em !important; }
</style>
""", unsafe_allow_html=True)


# ─── Initialise DB ────────────────────────────────────────────────────────────
db.init_db()


# ─── Session state defaults ───────────────────────────────────────────────────
def _init_state():
    defaults = {
        "page": "scan",
        "captured_frame": None,
        "captured_encoding": None,
        "matched_patient": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 FRPHS")
    st.markdown("**Face Recognition Patient History System**")
    st.markdown("---")

    page_icons = {"scan": "📷", "found": "✅", "register": "📝", "prescription": "💊"}
    page_labels = {
        "scan":         "🔬 Scan Patient",
        "found":        "✅ Patient Found",
        "register":     "📝 Register Patient",
        "prescription": "💊 Add Prescription",
    }
    nav_pages = ["scan", "register"]
    if st.session_state.matched_patient:
        nav_pages = ["scan", "found", "prescription"]

    for p in nav_pages:
        active = st.session_state.page == p
        btn_label = page_labels[p] + (" ◀" if active else "")
        if st.button(btn_label, key=f"nav_{p}", use_container_width=True):
            st.session_state.page = p
            st.rerun()

    st.markdown("---")

    # Stats
    all_patients = db.get_all_patients_info()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Patients", len(all_patients))
    with col2:
        if all_patients:
            total_rx = sum(
                len(db.get_prescriptions(p["patient_id"])) for p in all_patients
            )
            st.metric("Records", total_rx)
        else:
            st.metric("Records", 0)

    st.markdown("---")
    st.caption(f"📅 {datetime.now().strftime('%d %b %Y, %H:%M')}")


# ─── Helper: open webcam ──────────────────────────────────────────────────────
def capture_from_webcam():
    """Open webcam, return a single frame, and release immediately."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return None
    # Warm-up frames
    for _ in range(5):
        cap.read()
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: SCAN
# ═══════════════════════════════════════════════════════════════════════════════
def page_scan():
    st.markdown("# 📷 Patient Face Scanner")
    st.markdown("*Point the webcam at the patient and click **Capture Face** to identify them.*")

    col_cam, col_panel = st.columns([3, 2], gap="large")

    with col_cam:
        st.markdown('<p class="section-header">Camera Preview</p>', unsafe_allow_html=True)

        preview_placeholder = st.empty()
        btn_col1, btn_col2 = st.columns(2)

        with btn_col1:
            live_preview = st.button("🎥 Refresh Preview", use_container_width=True)
        with btn_col2:
            capture_btn = st.button("📸 Capture & Identify", use_container_width=True,
                                    type="primary")

        # Show either last captured or live preview
        frame_to_show = None
        if live_preview or capture_btn:
            frame_to_show = capture_from_webcam()

        if frame_to_show is not None:
            annotated, count = fu.draw_face_boxes(frame_to_show)
            preview_placeholder.image(fu.frame_to_pil(annotated),
                                      caption=f"Faces detected: {count}",
                                      use_container_width=True)
        elif st.session_state.captured_frame is not None:
            annotated, count = fu.draw_face_boxes(st.session_state.captured_frame)
            preview_placeholder.image(fu.frame_to_pil(annotated),
                                      caption="Last captured frame",
                                      use_container_width=True)
        else:
            preview_placeholder.markdown("""
<div class="card" style="text-align:center;padding:60px 20px;">
    <div style="font-size:4em;">📷</div>
    <p style="color:#7fb3d3;margin-top:12px;">Click <strong>Refresh Preview</strong> to see webcam feed,<br>
    then <strong>Capture & Identify</strong> to scan the patient.</p>
</div>
""", unsafe_allow_html=True)

        # Handle capture + identify
        if capture_btn:
            if frame_to_show is None:
                st.error("❌ Could not access webcam. Check that it is connected and not in use.")
            else:
                with st.spinner("🔍 Detecting and encoding face…"):
                    encoding = fu.encode_face(frame_to_show)
                    st.session_state.captured_frame = frame_to_show
                    st.session_state.captured_encoding = encoding

                if encoding is None:
                    st.markdown('<div class="warning-box">⚠️ No face detected. Please ensure the patient is facing the camera in good lighting.</div>',
                                unsafe_allow_html=True)
                    st.session_state.matched_patient = None
                else:
                    with st.spinner("🔄 Searching patient database…"):
                        all_pats = db.get_all_patients()
                        match = fu.compare_faces(all_pats, encoding)

                    if match:
                        patient_details = db.get_patient(match["patient_id"])
                        st.session_state.matched_patient = patient_details
                        st.markdown(f'<div class="success-box">✅ Patient Recognised: <strong>{patient_details["name"]}</strong></div>',
                                    unsafe_allow_html=True)
                        st.session_state.page = "found"
                        st.rerun()
                    else:
                        st.session_state.matched_patient = None
                        st.markdown('<div class="warning-box">🆕 Face not recognised. Redirecting to registration…</div>',
                                    unsafe_allow_html=True)
                        import time; time.sleep(1.5)
                        st.session_state.page = "register"
                        st.rerun()

    with col_panel:
        st.markdown('<p class="section-header">How It Works</p>', unsafe_allow_html=True)
        steps = [
            ("1", "📷", "Capture", "Camera takes a snapshot of the patient"),
            ("2", "🔍", "Detect",  "Face is located in the frame"),
            ("3", "🧬", "Encode",  "Face is converted to a unique 128-D vector"),
            ("4", "🔄", "Match",   "Compared against all stored patient encodings"),
            ("5", "📋", "Retrieve","History displayed if matched, or register if new"),
        ]
        for num, icon, title, desc in steps:
            st.markdown(f"""
<div class="card" style="margin:6px 0;padding:14px 18px;display:flex;align-items:center;gap:14px;">
    <div style="font-size:1.5em;">{icon}</div>
    <div>
        <div style="color:#64d1ff;font-weight:700;font-size:0.85em;">Step {num} — {title}</div>
        <div style="color:#a0cbe8;font-size:0.85em;">{desc}</div>
    </div>
</div>""", unsafe_allow_html=True)

        st.markdown('<p class="section-header">Recent Patients</p>', unsafe_allow_html=True)
        recent = db.get_all_patients_info()[-5:][::-1]
        if recent:
            for p in recent:
                rx = db.get_prescriptions(p["patient_id"])
                st.markdown(f"""
<div class="card" style="margin:4px 0;padding:10px 14px;">
    <span style="color:#e0eaf5;font-weight:600;">👤 {p['name']}</span>
    <span style="float:right;color:#64d1ff;font-size:0.8em;">{len(rx)} visit(s)</span><br>
    <span style="color:#7fb3d3;font-size:0.8em;">{p['gender']}, Age {p['age']}</span>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="card" style="color:#7fb3d3;text-align:center;">No patients registered yet.</div>',
                        unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: PATIENT FOUND
# ═══════════════════════════════════════════════════════════════════════════════
def page_found():
    patient = st.session_state.matched_patient
    if not patient:
        st.warning("No patient loaded. Please scan a patient first.")
        st.session_state.page = "scan"
        st.rerun()
        return

    prescriptions = db.get_prescriptions(patient["patient_id"])

    st.markdown(f"""
<div class="patient-banner">
    <h2>✅ {patient['name']}</h2>
    <p>🆔 Patient ID: <strong>{patient['patient_id']}</strong> &nbsp;|&nbsp;
       ⚧ Gender: <strong>{patient['gender']}</strong> &nbsp;|&nbsp;
       🎂 Age: <strong>{patient['age']}</strong></p>
    <p>📋 Total visits: <strong>{len(prescriptions)}</strong></p>
</div>
""", unsafe_allow_html=True)

    # Quick metrics
    m1, m2, m3, m4 = st.columns(4)
    unique_diseases = list({rx["disease"] for rx in prescriptions}) if prescriptions else []
    last_visit = prescriptions[0]["visit_date"] if prescriptions else "—"

    with m1:
        st.markdown(f'<div class="metric-box"><div class="num">{len(prescriptions)}</div><div class="lbl">Visits</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-box"><div class="num">{len(unique_diseases)}</div><div class="lbl">Conditions</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-box"><div class="num">{patient["age"]}</div><div class="lbl">Age</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-box"><div class="num" style="font-size:1em;padding-top:4px;">{last_visit}</div><div class="lbl">Last Visit</div></div>', unsafe_allow_html=True)

    st.markdown('<p class="section-header">Prescription History</p>', unsafe_allow_html=True)

    col_hist, col_actions = st.columns([3, 1], gap="large")

    with col_hist:
        if not prescriptions:
            st.markdown('<div class="card" style="text-align:center;color:#7fb3d3;padding:40px;">No prescriptions on record yet.</div>', unsafe_allow_html=True)
        else:
            for rx in prescriptions:
                st.markdown(f"""
<div class="rx-card">
    <div class="rx-date">📅 {rx['visit_date']}</div>
    <div class="rx-disease">🦠 {rx['disease']}</div>
    <div class="rx-label">Medicines</div>
    <div class="rx-value">💊 {rx['medicines']}</div>
    <div class="rx-label">Doctor Notes</div>
    <div class="rx-value">📝 {rx['doctor_notes'] if rx['doctor_notes'] else '—'}</div>
</div>""", unsafe_allow_html=True)

    with col_actions:
        st.markdown('<p class="section-header">Actions</p>', unsafe_allow_html=True)
        if st.button("💊 Add Prescription", use_container_width=True, type="primary"):
            st.session_state.page = "prescription"
            st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔬 Scan Another", use_container_width=True):
            st.session_state.captured_frame = None
            st.session_state.captured_encoding = None
            st.session_state.matched_patient = None
            st.session_state.page = "scan"
            st.rerun()

        if unique_diseases:
            st.markdown('<p class="section-header">Conditions</p>', unsafe_allow_html=True)
            for d in unique_diseases:
                st.markdown(f'<div class="card" style="padding:8px 12px;margin:4px 0;"><span style="color:#a8f0c6;">🦠 {d}</span></div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: REGISTER NEW PATIENT
# ═══════════════════════════════════════════════════════════════════════════════
def page_register():
    st.markdown("# 📝 Register New Patient")
    st.markdown("*Complete the form below to register the patient and store their face in the system.*")

    col_form, col_preview = st.columns([2, 1], gap="large")

    with col_preview:
        st.markdown('<p class="section-header">Captured Face</p>', unsafe_allow_html=True)
        if st.session_state.captured_frame is not None:
            enc = st.session_state.captured_encoding
            annotated, _ = fu.draw_face_boxes(st.session_state.captured_frame)
            st.image(fu.frame_to_pil(annotated), use_container_width=True,
                     caption="✅ Face ready for registration" if enc is not None
                             else "⚠️ No face detected")
            if enc is None:
                st.markdown('<div class="warning-box">⚠️ No face detected in the captured frame.<br>Go back and capture again.</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
<div class="card" style="text-align:center;padding:50px 20px;">
    <div style="font-size:3em;">📷</div>
    <p style="color:#7fb3d3;margin-top:12px;">No face captured yet.<br>Go to <strong>Scan Patient</strong> first.</p>
</div>""", unsafe_allow_html=True)

        if st.button("← Back to Scanner", use_container_width=True):
            st.session_state.page = "scan"
            st.rerun()

    with col_form:
        st.markdown('<p class="section-header">Patient Details</p>', unsafe_allow_html=True)

        with st.form("register_form"):
            name   = st.text_input("Full Name *", placeholder="e.g. John Doe")
            age    = st.number_input("Age *", min_value=0, max_value=120, value=30, step=1)
            gender = st.selectbox("Gender *", ["Male", "Female", "Other", "Prefer not to say"])

            st.markdown('<p class="section-header">Initial Prescription (Optional)</p>', unsafe_allow_html=True)
            disease  = st.text_input("Disease / Condition", placeholder="e.g. Hypertension")
            medicines= st.text_area("Medicines", placeholder="e.g. Amlodipine 5mg once daily", height=90)
            notes    = st.text_area("Doctor Notes", placeholder="e.g. Follow up in 4 weeks", height=90)

            submitted = st.form_submit_button("✅ Register Patient", type="primary", use_container_width=True)

        if submitted:
            if not name.strip():
                st.error("❌ Patient name is required.")
            elif st.session_state.captured_encoding is None:
                st.error("❌ No face encoding available. Please capture the patient's face first.")
            else:
                with st.spinner("💾 Saving patient…"):
                    pid = db.add_patient(name.strip(), int(age), gender,
                                         st.session_state.captured_encoding)
                    if disease.strip():
                        db.add_prescription(pid, disease.strip(),
                                            medicines.strip(), notes.strip())

                patient_details = db.get_patient(pid)
                st.session_state.matched_patient = patient_details
                st.success(f"✅ Patient **{name}** registered successfully! (ID: {pid})")
                import time; time.sleep(1.5)
                st.session_state.page = "found"
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: ADD PRESCRIPTION
# ═══════════════════════════════════════════════════════════════════════════════
def page_prescription():
    patient = st.session_state.matched_patient
    if not patient:
        st.warning("No patient loaded. Please scan a patient first.")
        st.session_state.page = "scan"
        st.rerun()
        return

    st.markdown(f"# 💊 Add Prescription")
    st.markdown(f"*Adding prescription for **{patient['name']}** (ID: {patient['patient_id']})*")

    col_form, col_hist = st.columns([2, 1], gap="large")

    with col_form:
        st.markdown('<p class="section-header">Prescription Details</p>', unsafe_allow_html=True)
        with st.form("prescription_form"):
            disease   = st.text_input("Disease / Condition *", placeholder="e.g. Type 2 Diabetes")
            medicines = st.text_area("Medicines *", placeholder="e.g. Metformin 500mg twice daily\nGlipizide 5mg once daily", height=120)
            notes     = st.text_area("Doctor Notes", placeholder="e.g. Monitor blood sugar weekly, reduce carb intake", height=100)
            submitted = st.form_submit_button("💾 Save Prescription", type="primary", use_container_width=True)

        if submitted:
            if not disease.strip():
                st.error("❌ Disease / condition is required.")
            elif not medicines.strip():
                st.error("❌ Medicines field is required.")
            else:
                with st.spinner("💾 Saving prescription…"):
                    rx_id = db.add_prescription(
                        patient["patient_id"],
                        disease.strip(), medicines.strip(), notes.strip()
                    )
                st.success(f"✅ Prescription saved! (RX ID: {rx_id})")
                import time; time.sleep(1.2)
                st.session_state.page = "found"
                st.rerun()

        if st.button("← Back to Patient History", use_container_width=True):
            st.session_state.page = "found"
            st.rerun()

    with col_hist:
        st.markdown('<p class="section-header">Previous Prescriptions</p>', unsafe_allow_html=True)
        prev = db.get_prescriptions(patient["patient_id"])[:3]
        if prev:
            for rx in prev:
                st.markdown(f"""
<div class="rx-card" style="padding:12px 16px;">
    <div class="rx-date">📅 {rx['visit_date']}</div>
    <div class="rx-disease" style="font-size:0.95em;">🦠 {rx['disease']}</div>
    <div class="rx-value" style="font-size:0.85em;">💊 {rx['medicines'][:80]}{'…' if len(rx['medicines'])>80 else ''}</div>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="card" style="color:#7fb3d3;text-align:center;">No previous records.</div>', unsafe_allow_html=True)


# ─── Router ───────────────────────────────────────────────────────────────────
PAGE_MAP = {
    "scan":         page_scan,
    "found":        page_found,
    "register":     page_register,
    "prescription": page_prescription,
}

PAGE_MAP.get(st.session_state.page, page_scan)()

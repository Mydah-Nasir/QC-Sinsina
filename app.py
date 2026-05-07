import streamlit as st
import base64
import json
from PIL import Image
import io
from google import genai
from google.genai import types
import re
import pandas as pd
from datetime import datetime
import tempfile
import os
import fitz  # PyMuPDF

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Radiographic Report Extractor",
    page_icon="🔍",
    layout="wide"
)

# ---------------- SESSION STATE ----------------
if 'current_results' not in st.session_state:
    st.session_state.current_results = None

# ---------------- GEMINI CLIENT ----------------
@st.cache_resource
def init_gemini_client():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
            return client, None
        else:
            return None, "GEMINI_API_KEY not found"
    except Exception as e:
        return None, str(e)

client, error = init_gemini_client()

# ---------------- PDF HANDLING ----------------
def convert_pdf_to_images(pdf_bytes: bytes, dpi: int = 150):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(pdf_bytes)
            tmp_path = tmp_file.name
        
        doc = fitz.open(tmp_path)
        images = []
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            zoom = dpi / 72
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            images.append(img)
        
        doc.close()
        os.unlink(tmp_path)
        return images
    except Exception as e:
        st.error(f"PDF conversion failed: {str(e)}")
        return []

# ---------------- SIMPLE PROMPT - EXTRACT EVERYTHING ----------------
EXTRACTION_PROMPT = """You are an expert NDT radiographic report inspector. Extract ALL text data from this radiographic inspection report.

Identify which company this report is from (DJC, KNDT, SOGEC, SGS, or ITIS).

Extract EVERY piece of information you can find including but not limited to:
- Report number, date, company name
- Client name, project name, job number, PO number, location
- Component type, material, diameter, thickness, welding process
- Radiation source, source strength, source size, SOD, OFD, film brand, screen used, IQI information
- ALL exposures from the findings table (every row with location, indication, accept/reject status)
- Technician names, evaluator names, RTFI numbers
- Any notes, remarks, or additional information
- Any dates mentioned
- Any standard codes (ASME, API, etc.)

Return the data as a JSON object. Organize it logically. Do not miss any data. If you see a table with multiple rows, extract EVERY row. Include EVERY field you find on the report.

OUTPUT ONLY VALID JSON. NO OTHER TEXT."""

# ---------------- EXTRACTION FUNCTION ----------------
def extract_radiographic_data(image: Image.Image):
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='PNG')
    img_byte_arr = img_byte_arr.getvalue()
    
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[
                types.Part.from_text(text=EXTRACTION_PROMPT),
                types.Part.from_bytes(data=img_byte_arr, mime_type='image/png')
            ]
        )
        
        content = response.text
        # Extract JSON
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            return json.loads(match.group())
        return {"raw_text": content, "error": "Could not parse JSON"}
    except Exception as e:
        return {"error": str(e)}

# ---------------- PROCESS FILE ----------------
def process_file(uploaded_file):
    file_bytes = uploaded_file.read()
    filename = uploaded_file.name
    results = []
    
    if filename.lower().endswith('.pdf'):
        images = convert_pdf_to_images(file_bytes)
        for page_idx, img in enumerate(images):
            result = extract_radiographic_data(img)
            result["_source_file"] = filename
            result["_page"] = page_idx + 1
            result["_total_pages"] = len(images)
            results.append(result)
    else:
        img = Image.open(io.BytesIO(file_bytes))
        result = extract_radiographic_data(img)
        result["_source_file"] = filename
        result["_page"] = 1
        result["_total_pages"] = 1
        results.append(result)
    
    return results

# ---------------- UI ----------------
st.title("🔍 Radiographic Inspection Report Extractor")
st.markdown("Automatically extracts **ALL data** from DJC, KNDT, SOGEC, SGS, and ITIS reports")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/document-search.png", width=80)
    st.markdown("---")
    
    if client and not error:
        st.success("✅ Gemini API Connected")
    else:
        st.error(f"❌ {error or 'API Not Connected'}")
        st.info("Add to `.streamlit/secrets.toml`:\n`GEMINI_API_KEY = 'your_key'`")
    
    st.markdown("---")
    st.subheader("Supported Companies")
    st.markdown("""
    - 🏭 **DJC** (Durat Al-Jubail)
    - 🔧 **KNDT Arabia**
    - 📊 **SOGEC**
    - 🌍 **SGS**
    - 🔬 **ITIS**
    """)
    
    st.markdown("---")
    st.subheader("What gets extracted")
    st.markdown("""
    - **Everything** on the report
    - All table rows (every exposure)
    - All header fields
    - All dates, numbers, codes
    - Technician and evaluator names
    - Accept/Reject decisions
    - Any notes or remarks
    """)

# File upload
uploaded_files = st.file_uploader(
    "Upload Reports (Images or PDFs)",
    type=["jpg", "jpeg", "png", "pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    st.success(f"✅ {len(uploaded_files)} file(s) selected")
    
    if st.button("🚀 EXTRACT ALL DATA", type="primary", use_container_width=True):
        all_results = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Processing: {uploaded_file.name}")
            results = process_file(uploaded_file)
            all_results.extend(results)
            progress_bar.progress((idx + 1) / len(uploaded_files))
        
        status_text.empty()
        progress_bar.empty()
        
        if all_results:
            st.session_state.current_results = all_results
            st.success(f"✅ Extracted {len(all_results)} report(s)!")
        else:
            st.error("❌ No data extracted. Check files and try again.")

# Display results
if st.session_state.current_results:
    results = st.session_state.current_results
    
    st.markdown("---")
    st.subheader(f"📊 Extraction Results ({len(results)} report(s))")
    
    # Report selector
    report_options = [f"{r.get('_source_file', 'Unknown')} (Page {r.get('_page', 1)})" for r in results]
    selected_idx = st.selectbox("Select Report", range(len(report_options)), format_func=lambda x: report_options[x])
    
    if selected_idx is not None:
        report = results[selected_idx]
        
        # Check for errors
        if "error" in report:
            st.error(f"Extraction error: {report['error']}")
            if "raw_text" in report:
                st.text_area("Raw Response", report["raw_text"], height=200)
        else:
            # Display the extracted data
            st.json(report)
            
            # Download buttons
            col1, col2 = st.columns(2)
            
            with col1:
                json_str = json.dumps(report, indent=2, ensure_ascii=False)
                st.download_button(
                    "📥 Download This Report (JSON)",
                    json_str,
                    f"report_{report.get('_source_file', 'unknown')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    "application/json"
                )
            
            with col2:
                # Try to create CSV if exposures exist
                if "exposures" in report and report["exposures"]:
                    df = pd.DataFrame(report["exposures"])
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "📊 Download Exposures (CSV)",
                        csv,
                        f"exposures_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        "text/csv"
                    )
    
    # Download all results
    st.markdown("---")
    st.subheader("📦 Download All Results")
    
    all_json = json.dumps(results, indent=2, ensure_ascii=False)
    st.download_button(
        "📥 Download All Reports (JSON)",
        all_json,
        f"all_reports_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        "application/json",
        use_container_width=True
    )
    
    # Clear button
    if st.button("🗑️ Clear All Results", type="secondary", use_container_width=True):
        st.session_state.current_results = None
        st.rerun()

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>🔍 Extracts ALL data from radiographic reports | Powered by Gemini AI</div>",
    unsafe_allow_html=True
)
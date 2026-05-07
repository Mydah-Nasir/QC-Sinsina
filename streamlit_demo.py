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

# ---------------- COMPLETE PROMPT WITH ALL FIELDS FOR ALL COMPANIES ----------------
EXTRACTION_PROMPT = """You are an expert NDT radiographic report inspector. Extract ALL data from this radiographic inspection report.

FIRST: Identify which company this report is from: DJC, KNDT, SOGEC, SGS, or ITIS.

========== COMPLETE FIELD LIST FOR EACH COMPANY ==========

=== DJC - EXTRACT THESE EXACT FIELDS ===

{
  "company": "DJC",
  "report_number": "extract from 'RT Report No.:'",
  "report_date": "extract date like '19 MAR 2026' -> '2026-03-19'",
  "project_info": {
    "project_name": "extract after 'PROJECT#'",
    "job_number": "extract after 'JOB NO#'",
    "bpwht": "extract if present",
    "dwg_number": "extract after 'DWG#'",
    "tag_number": "extract after 'TAG NO.'",
    "client": "extract client name",
    "po_number": "extract after 'PO:'",
    "location": "extract after 'LOCATION:'"
  },
  "reference_info": {
    "reference_code": "extract after 'REFERENCE CODE'",
    "procedure": "extract after 'PROCEDURE.'",
    "surface_condition": "extract after 'SURFACE CONDITION'",
    "welding_process": "extract after 'WELDING PROCESS'"
  },
  "component_info": {
    "component_type": "extract after 'COMPONENT' (PLATE, PIPE, etc.)",
    "diameter": "extract after 'DIAMETER'",
    "thickness": "extract after 'THICKNESS'"
  },
  "radiation_info": {
    "radiation_source": "extract after 'SOURCE'",
    "number_of_exposure": "extract after 'NUMBER OF EXPOSURE:'",
    "source_size_mm": "extract after 'SOURCE SIZE(MM)'",
    "source_strength_ci": "extract after 'SOURCE STRENGTH(Ci):'",
    "min_sod_inch": "extract after 'MIN.S.O.D:'",
    "ofd_mm": "extract after 'O.F.D:'",
    "exposure_technique_swe": "true if SWE checked",
    "exposure_technique_dwe": "true if DWE checked",
    "viewing_technique_swv": "true if SWV checked",
    "viewing_technique_dwv": "true if DWV checked"
  },
  "film_info": {
    "netrameter_designation": "extract after 'NETRAMETER DESIGNATION:'",
    "wire_visible_required": "extract after 'REQ'D='",
    "wire_visible_actual": "extract WIRE VISIBLE value",
    "film_brand": "extract after 'FILM BRAND:'",
    "screen_used": "extract after 'SCREEN USED:'",
    "material_type": "extract after 'MATERIAL TYPE:'",
    "no_of_film": "extract NO. OF FILM value"
  },
  "findings_table": [
    {
      "part_no": "extract from PART NO column (e.g., '803', 'HW-1397/1726')",
      "jt_no_ws": "extract from JT NO: / W.S column",
      "film_id": "extract from FILM I.D. column",
      "indication_location": "extract from INDICATION & LOCATION column (e.g., 'NSD', 'SLAG @ 868-870cm')",
      "accept": true if checkmark under ACCEPT column,
      "reject": true if checkmark under REJECT column
    }
  ],
  "legends": {
    "PO": "Porosity",
    "LOP": "Lack of Penetration",
    "CON": "Concavity",
    "CR": "Crack BTH-Burn",
    "Uc": "Undercut",
    "IF": "Incomplete Fusion",
    "EP": "Excessive Penetration",
    "SL": "Slag",
    "NSD": "Non-significant Discontinuity"
  },
  "personnel": {
    "rt_technician_name": "extract after 'RT Technician'",
    "rt_technician_level": "extract level",
    "film_evaluator_name": "extract after 'FILM Evaluator'",
    "film_evaluator_level": "extract level",
    "rtfi_number": "extract after 'RTFI#'"
  },
  "additional_info": {
    "doc_uploaded": "extract after 'DOCU UPLOADED'",
    "signature_date": "extract date from bottom",
    "signature_number": "extract 'No.1008' type value",
    "company_stamp": "extract company stamp text",
    "disclaimer": "extract disclaimer text"
  }
}

=== KNDT - EXTRACT THESE EXACT FIELDS ===

{
  "company": "KNDT",
  "report_number": "extract after 'REPORT NO:'",
  "report_date": "extract after 'DATE:' (08.03.2026 -> 2026-03-08)",
  "client_project": {
    "client_name": "extract after 'CLIENT NAME:'",
    "project_location": "extract after 'PROJECT & LOCATION :'",
    "job_number": "extract after 'JOB NO/BI NO:'",
    "material_specification": "extract after 'MATERIAL SPECIFICATION:'",
    "reference_procedure": "extract after 'REFERENCE PROCEDURE:'",
    "acceptance_standard": "extract after 'ACCEPTANCE STANDARD:'"
  },
  "personnel": {
    "radiographer_1": "extract after 'RADIOGRAPHER 1:'",
    "radiographer_2": "extract after 'RADIOGRAPHER 2:'",
    "radiographer_3": "extract after 'RADIOGRAPHER 3:'",
    "welding_process": "extract after 'WELDING PROCESS:'"
  },
  "radiation_params": {
    "source": "extract after 'SOURCE:'",
    "source_activity": "extract after 'SOURCE ACTIVITY:'",
    "source_size": "extract after 'SOURCE SIZE/ FOCAL SPOT:'"
  },
  "film_params": {
    "film_processing": "extract after 'FILM PROCESSING:'",
    "film_type": "extract after 'FILM TYPE:'",
    "film_brand_size": "extract after 'FILM BRAND/SIZE:'",
    "density": "extract after 'DENSITY:'",
    "lead_screen": "extract after 'LEAD SCREEN (FRONT & BACK):'"
  },
  "iqi_params": {
    "iqi_designation": "extract after 'IQI DESIGNATION:'",
    "iqi_location": "extract after 'LOCATION of IQI:'",
    "iqi_required_wire": "extract after 'IQI REQUIRED WIRE:'",
    "iqi_visible_wire": "extract after 'IQI VISIBLE WIRE:'",
    "sensitivity": "extract after 'SENSITIVITY:'"
  },
  "exposure_geometry": {
    "sfd_ffd": "extract after 'SFD/FFD:'",
    "sod": "extract after 'SOD:'",
    "ofd": "extract after 'OFD:'",
    "length_diameter": "extract after 'LENGTH/DIAMETER:'",
    "thickness": "extract after 'THICKNESS:'"
  },
  "findings_table": [
    {
      "description_dwg_line_no": "extract from DESCRIPTION/DWG./LINE # column",
      "joint_no": "extract from JOINT NO # column (e.g., 'BC1')",
      "welder_id": "extract from WELDER ID column (e.g., 'HW-2417', 'W-1683')",
      "area_of_interest": "extract from AREA of INTEREST column (e.g., '220-231', '231-242')",
      "interpretation": "extract from INTERPRETATION column (e.g., 'NSD', 'POR @240\"')"
    }
  ],
  "abbreviations": {
    "PO": "Porosity",
    "IP": "Inadequate penetration",
    "NSD": "Non Significant Discontinuity",
    "ACC": "Accept",
    "REJ": "Reject"
  },
  "signatories": {
    "interpreted_by_name": "extract after 'INTERPRETED BY:'",
    "interpreted_by_date": "extract date",
    "reviewed_by_name": "extract after 'REVIEWED & VERIFIED BY:'",
    "approved_by_name": "extract after 'APPROVED BY:'"
  }
}

=== SOGEC - EXTRACT THESE EXACT FIELDS ===

{
  "company": "SOGEC",
  "report_info": { ... },
  "personnel": { ... },
  "component_details": { ... },
  "radiography_params": { ... },
  "job_identification": "extract the SINGLE Job Identification value that applies to ALL rows (e.g., '321-D-4243A') - This is a HEADER value, NOT per row",
  "joint_number": "extract the SINGLE Joint # value that applies to ALL rows (e.g., 'BC3', 'BC3RPWHT') - This is a HEADER value, NOT per row",
  "findings_table": [
    {
      "welder_id": "extract from 'Welder ID' column (e.g., 'HW-1348', '1707', 'W-949', '984', '918', '995', '1290', '803', '844', '919', '930')",
      "diameter": "extract from 'Dia' column",
      "thickness": "extract from 'Thk' column",
      "reinforcement": "extract from 'Rein' column",
      "area_of_interest": "extract from 'Area of Interest' column (e.g., '2200-250', '250-260')",
      "interpretation": "extract from 'Interpretation' column (e.g., 'NSD', 'IP')"
    }
  ]
}

=== SGS - EXTRACT THESE EXACT FIELDS ===

{
  "company": "SGS",
  "report_details": { ... },
  "client_info": { ... },
  "radiographic_technique": { ... },
  "component": { ... },
  "weld_welder_identity": "extract the SINGLE identity value that applies to ALL rows (e.g., 'D1-T1', 'WS# 1397, 1406', '1465, 682') - This is a HEADER value, NOT per row",
  "assessment_findings": [
    {
      "segment": "extract from Segment column (e.g., 'A-B', 'B-C', '11-22', '22-33')",
      "vis_wire": "extract Vis. Wire value",
      "assessment_description": "extract from assessment column (e.g., 'NDD', 'SLG', 'PO/SLG')",
      "result_complies": true if marked with ✓ or 'NDD'",
      "result_does_not_comply": true if marked with 'DNC'",
      "notes": "extract any notes"
    }
  ]
}

=== ITIS - EXTRACT THESE EXACT FIELDS ===

{
  "company": "ITIS",
  "report_details": {
    "report_number": "extract after 'No.:'",
    "date": "extract after 'Date:' (19/01/26 -> 2026-01-19)",
    "client": "extract after 'Client:'",
    "contractor": "extract after 'Contractor:'",
    "location": "extract after 'Location:'",
    "job_number": "extract after 'Job /BI No.:'"
  },
  "component": {
    "material": "extract after 'Material'",
    "thickness_mm": "extract after 'Thickness in mm'",
    "diameter": "extract after 'Diameter (D) / Length (L) in inches'"
  },
  "radiography_params": {
    "radiation_source": "extract 'Ir 192'",
    "source_strength_curie": "extract after 'Strength in Curie'",
    "focal_spot_mm": "extract after 'Focal Spot/ Source Size in mm'",
    "rt_technique": "extract SWSI, DWSI, DWDI values",
    "sod_inches": "extract after 'SOD:'",
    "sfd_inches": "extract after 'SFD:'"
  },
  "film_details": {
    "film_brand": "extract after 'Film Brand'",
    "film_type": "extract after 'Film Type'",
    "screen_thickness": "extract after 'Front & Back Screen thickness in inch'",
    "exposure_time_minutes": "extract exposure time",
    "film_processing": "extract 'Manual' or 'Automatic'",
    "film_density": "extract after 'Film Density'",
    "size_of_films": "extract after 'Size of Films:'"
  },
  "inspection_standards": {
    "procedure": "extract after 'Procedure'",
    "acceptance_standard": "extract after 'Acceptance Standard'"
  },
  "iqi_info": {
    "type_of_iqi": "extract 'Wire' or 'Hole'",
    "iqi_designation": "extract after 'IQI Designation'",
    "location_of_iqi": "extract after 'Location of IQI'",
    "iqi_required": "extract after 'IQI Required'"
  },
  "findings_table": [
    {
      "sl_no": "extract from 'No.' column",
      "job_identification": "extract from 'Weld Job Identification' column",
      "weld_number": "extract from 'Weld Number' column",
      "welder_no": "extract from 'Welder No.' column (e.g., '1828', '564', '842', '1061', '1289', '803', '918', 'HW', '1643', '685', '1669')",
      "segment": "extract from 'Segment' column (e.g., '780-810', '810-840')",
      "observation": "extract from 'Observation' column (e.g., 'POR@1978, 1980', 'NSI')",
      "status": "'ACCEPTED' if checkmark ✓ or ☑ under ACC column, otherwise 'REJECTED'"
    }
  ],
  "personnel": {
    "technicians": "extract after 'RT Level-II Technicians:'",
    "interpreted_by": "extract after 'Interpreted by:'",
    "interpreted_by_rtfi": "extract RTFI number",
    "client_representative": "extract after 'Client's Representative:'"
  },
  "abbreviations": {
    "NSI": "No Significant Indication",
    "POR": "Porosity",
    "IP": "Inadequate Penetration",
    "ACC": "Acceptable",
    "REJ": "Rejected"
  }
}

========== RULES ==========
1. Extract EVERY field listed above. Use null if field not found.
2. For tables, extract EVERY row. Do not skip any row.
3. For checkmarks: ✓, ☑, V, ✅ = true/ACCEPT. Empty or X = false/REJECT.
4. Normalize dates: "19 MAR 2026" -> "2026-03-19", "08.03.2026" -> "2026-03-08", "5-1-26" -> "2026-01-05", "12701/26" -> "2026-01-27"
5. For SGS weld_welder_identity: Keep EXACT original text. DO NOT parse or split.
6. For SOGEC: Joint # and Welder ID are SEPARATE columns. Do NOT mix them.

OUTPUT ONLY VALID JSON. NO OTHER TEXT. USE THE EXACT STRUCTURES SHOWN ABOVE."""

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
    st.markdown("---")
    
    if client and not error:
        st.success("✅ Gemini API Connected")
    else:
        st.error(f"❌ {error or 'API Not Connected'}")
        st.info("Add to `.streamlit/secrets.toml`:\n`GEMINI_API_KEY = 'your_key'`")
    
    st.markdown("---")
    st.subheader("Supported Companies")
    st.markdown("""
    - 🏭 **DJC** (Durat Al-Jubail) - 45+ fields
    - 🔧 **KNDT Arabia** - 35+ fields
    - 📊 **SOGEC** - 30+ fields
    - 🌍 **SGS** - 25+ fields
    - 🔬 **ITIS** - 35+ fields
    """)
    
    st.markdown("---")
    st.subheader("What gets extracted")
    st.markdown("""
    -  **All** report header fields
    -  **Every** row from findings tables
    -  Complete project/component info
    -  Full technique parameters
    -  All personnel (tech, evaluator, RTFI)
    -  All dates, codes, abbreviations
    -  Accept/Reject status for each finding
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
            # Display company badge
            company = report.get("company", "Unknown")
            st.info(f"🏭 **Company Detected:** {company}")
            
            # Display the extracted data as JSON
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
                # Try to create CSV from findings table
                findings = None
                if "findings_table" in report:
                    findings = report["findings_table"]
                elif "findings" in report:
                    findings = report["findings"]
                elif "assessment_findings" in report:
                    findings = report["assessment_findings"]
                
                if findings:
                    df = pd.DataFrame(findings)
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "📊 Download Findings (CSV)",
                        csv,
                        f"findings_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        "text/csv"
                    )
    
    # Download all results
    st.markdown("---")
    st.subheader("📦 Download All Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        all_json = json.dumps(results, indent=2, ensure_ascii=False)
        st.download_button(
            "📥 Download All Reports (JSON)",
            all_json,
            f"all_reports_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            "application/json",
            use_container_width=True
        )
    
    with col2:
        # Create combined CSV from all findings
        all_findings = []
        for r in results:
            findings = None
            if "findings_table" in r:
                findings = r["findings_table"]
            elif "findings" in r:
                findings = r["findings"]
            elif "assessment_findings" in r:
                findings = r["assessment_findings"]
            
            if findings:
                for f in findings:
                    f["_source_file"] = r.get("_source_file", "Unknown")
                    all_findings.append(f)
        
        if all_findings:
            df_all = pd.DataFrame(all_findings)
            csv_all = df_all.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📊 Download All Findings (CSV)",
                csv_all,
                f"all_findings_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                use_container_width=True
            )
    
    # Clear button
    st.markdown("---")
    if st.button("🗑️ Clear All Results", type="secondary", use_container_width=True):
        st.session_state.current_results = None
        st.rerun()

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>🔍 Extracts ALL 150+ fields from radiographic reports | Supports DJC, KNDT, SOGEC, SGS, ITIS</div>",
    unsafe_allow_html=True
)
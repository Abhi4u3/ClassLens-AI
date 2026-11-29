
import json
import io
import os
import tempfile

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.pipeline import analyze_classroom_video
from src.hybrid_engine import MODEL



def format_metric(value, digits=2, suffix=""):
    return "N/A" if value is None else f"{value:.{digits}f}{suffix}"


def build_pdf(report):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.pagesizes import A4
    from xml.sax.saxutils import escape
    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    story = []
    def add(text, style="BodyText"):
        story.append(Paragraph(escape(str(text)), styles[style]))
        story.append(Spacer(1, 6))
    add("HUMANITI AI | Classroom assessment", "Title")
    add("Experimental research prototype — human review required")
    add("Provisional rating: " + str(report.get("classification") or "Insufficient evidence"))
    add("Overall score: " + str(report.get("overall_score")))
    add("Rubric coverage: " + str(report.get("evidence_coverage", "N/A")) + "% (not confidence)")
    add("Development evaluation: 1/4 correct; no independent validation.")
    add("Rubric breakdown", "Heading2")
    for key, value in report.get("scores", {}).items():
        add(f"{key.title()}: {value if value is not None else 'Insufficient evidence'}")
    for title, key in [("Technical findings", "technical_observations"), ("Limitations", "limitations")]:
        add(title, "Heading2")
        for item in report.get(key, []):
            add(item)
    add("Teaching observations are excluded from this export by default because generated text may contain participant names. Review them privately in the application.")
    SimpleDocTemplate(buffer, pagesize=A4, title="ClassLens AI assessment").build(story)
    return buffer.getvalue()


st.set_page_config(
    page_title="HUMANTI AI",
    page_icon="🎓",
    layout="wide"
)


st.markdown("""
<style>
    .stApp {
        background-color: #0f172a;
        color: #f1f5f9;
    }

    .main-title {
        font-size: 44px;
        font-weight: 800;
        color: #60a5fa;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 18px;
        margin-bottom: 25px;
    }

    [data-testid="stMetric"] {
        background-color: #1e293b;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
    }
</style>
""", unsafe_allow_html=True)


st.markdown(
    '<div class="main-title">HUMANITI AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Classroom Quality Assessment'
    '</div>',
    unsafe_allow_html=True
)


with st.sidebar:

    st.header("About HUMANITY AI")

    st.write(
        "An experimental multimodal AI system "
        "for analysing online classroom recordings."
    )

    st.subheader("Technology")

    st.write("""
    - Faster Whisper
    - Local Ollama assessment model
    - FFmpeg
    - OpenCV
    - Python
    - Streamlit
    """)

    st.caption(f"Assessment model: {MODEL}")

    st.subheader("Processing device")

    device = st.selectbox(
        "Select device",
        ["cpu", "cuda"]
    )

    st.caption(
        "CPU is the tested configuration."
    )

    st.warning(
        "Experimental assessment. "
        "Human review is required."
    )


st.info(
    "Upload an authorised classroom recording "
    "to generate an experimental quality "
    "assessment and actionable observations."
)

uploaded_file = st.file_uploader(
    "Upload classroom recording",
    type=["mp4", "mkv", "mov"],
    on_change=lambda: st.session_state.pop("assessment_result", None)
)

if uploaded_file is not None:

    st.write(
        f"File size: "
        f"{uploaded_file.size / (1024 ** 2):.2f} MB"
    )

    if st.button(
        "Analyse Classroom",
        type="primary",
        width="stretch"
    ):

        st.session_state.pop(
            "assessment_result",
            None
        )

        progress_bar = st.progress(0)

        status = st.empty()

        temp_path = None

        def show_progress(progress, message):

            progress_bar.progress(
                min(max(float(progress), 0), 1)
            )

            status.info(message)

        try:

            suffix = os.path.splitext(
                uploaded_file.name
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp:

                temp_path = temp.name
                temp.write(
                    uploaded_file.getbuffer()
                )

                temp_path = temp.name

            result = analyze_classroom_video(
                temp_path,
                device=device,
                progress_callback=show_progress
            )

            st.session_state[
                "assessment_result"
            ] = result

            progress_bar.progress(100)

            status.success(
                "Assessment completed successfully."
            )

        except Exception as error:

            status.error(
                f"Assessment failed: "
                f"{type(error).__name__}"
            )

        finally:

            if temp_path and os.path.exists(temp_path):

                try:
                    os.remove(temp_path)

                except OSError:
                    st.warning(
                        "Temporary file cleanup failed."
                    )


result = st.session_state.get(
    "assessment_result"
)

if result:

    st.divider()

    st.header("Classroom Assessment Report")

    classification = result.get(
        "classification"
    )

    score = result.get(
        "overall_score"
    )

    coverage = result.get(
        "evidence_coverage",
        0
    )

    processing_time = result.get(
        "total_processing_seconds",
        0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Provisional classification",
        classification or "Insufficient evidence"
    )

    c2.metric(
        "Overall score",
        f"{score:.1f}/100"
        if score is not None
        else "N/A"
    )

    c3.metric(
        "Rubric coverage",
        f"{coverage:.1f}%"
    )

    c4.metric(
        "Processing time",
        f"{processing_time / 60:.1f} min"
    )

    st.warning(
        "This prototype has not demonstrated "
        "reliable classification accuracy. "
        "Use its observations as review aids, "
        "not as definitive teacher evaluations."
    )

    colors = {"Excellent": "#15803d", "Good": "#2563eb", "Average": "#a16207", "Poor": "#b91c1c"}
    if classification in colors:
        st.markdown(f'<div style="background:{colors[classification]};padding:12px;border-radius:8px;color:white;font-weight:600">Experimental rating: {classification} — human review required</div>', unsafe_allow_html=True)

    st.subheader("Evidence screening")
    raw = result.get("raw_observation_count")
    rejected = result.get("rejected_observation_count")
    e1, e2, e3 = st.columns(3)
    e1.metric("Screened observations", raw if raw is not None else "N/A")
    e2.metric("Rejected observations", rejected if rejected is not None else "N/A")
    e3.metric("Retained observations", len(result.get("observations", [])))
    st.caption("Screening rejects generic descriptions; it does not verify interpretation. Rubric coverage is not confidence or accuracy.")

    if classification is None:

        st.warning(
            "Insufficient evidence for an "
            "overall quality classification."
        )

    if result.get("errors"):

        st.warning(
            f"{len(result['errors'])} assessment "
            "operations encountered errors."
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Quality Breakdown",
        "Teaching Observations",
        "Technical Analysis",
        "Limitations"
    ])

    with tab1:

        st.subheader("Teaching quality criteria")

        scores = result.get(
            "scores",
            {}
        )

        valid_scores = {
            key.replace("_", " ").title(): value

            for key, value in scores.items()

            if value is not None
        }

        if valid_scores:

            fig = go.Figure(
                go.Bar(
                    x=list(valid_scores.values()),
                    y=list(valid_scores.keys()),
                    orientation="h",
                    marker_color="#60a5fa",
                    text=[
                        f"{v:.1f}"
                        for v in valid_scores.values()
                    ],
                    textposition="auto"
                )
            )

            fig.update_layout(
                template="plotly_dark",
                xaxis_range=[0, 100],
                xaxis_title="Rubric score",
                height=350,
                paper_bgcolor="#0f172a",
                plot_bgcolor="#1e293b"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        missing = [
            key.title()
            for key, value in scores.items()
            if value is None
        ]

        if missing:

            st.caption(
                "Insufficient evidence for: "
                + ", ".join(missing)
            )

    with tab2:

        left, right = st.columns(2)

        with left:

            st.subheader("Observed strengths")

            strengths = result.get(
                "strengths",
                []
            )

            if strengths:

                for item in strengths:
                    st.success(item)

            else:

                st.info(
                    "No validated strengths identified."
                )

        with right:

            st.subheader("Areas for improvement")

            improvements = result.get(
                "improvements",
                []
            )

            if improvements:

                for item in improvements:
                    st.warning(item)

            else:

                st.info(
                    "No validated shortcomings identified. "
                    "This does not establish their absence."
                )

        st.subheader("Timestamped evidence")

        observations = result.get(
            "observations",
            []
        )

        if observations:

            evidence = pd.DataFrame(
                observations
            )

            columns = [
                column
                for column in [
                    "timestamp",
                    "section",
                    "criterion",
                    "level",
                    "observation"
                ]
                if column in evidence.columns
            ]

            st.dataframe(
                evidence[columns],
                width="stretch",
                hide_index=True
            )

        else:

            st.info(
                "No validated evidence available."
            )

    with tab3:

        audio = result.get(
            "audio_metrics",
            {}
        )

        video = result.get(
            "video_metrics",
            {}
        )

        transcription = result.get(
            "transcription",
            {}
        )

        st.subheader("Audio analysis")

        a1, a2, a3 = st.columns(3)

        a1.metric(
            "Quiet audio",
            format_metric(audio.get("quiet_percentage"), 2, '%')
        )

        a2.metric(
            "Active volume",
            format_metric(audio.get("mean_active_volume_db"), 2, ' dB')
        )

        a3.metric(
            "Audio clipping",
            format_metric(audio.get("clipping_percentage"), 4, '%')
        )

        st.subheader("Visual analysis")

        v1, v2, v3 = st.columns(3)

        v1.metric(
            "Average brightness",
            format_metric(video.get("average_brightness"), 2, '')
        )

        v2.metric(
            "Dark frames",
            format_metric(video.get("dark_frame_percentage"), 2, '%')
        )

        v3.metric(
            "Sampled frames",
            video.get("sampled_frames", "N/A")
        )

        st.subheader("Transcription analysis")

        t1, t2, t3 = st.columns(3)

        t1.metric(
            "Detected language",
            transcription.get("language", "Unknown")
        )

        t2.metric(
            "Transcribed words",
            transcription.get("word_count", "N/A")
        )

        t3.metric(
            "Speech segments",
            transcription.get("segment_count", "N/A")
        )

        probability = transcription.get(
            "language_probability",
            None
        )

        st.caption(
            "Language detection probability: " +
            (f"{probability * 100:.1f}%" if probability is not None else "N/A")
        )

        for observation in result.get(
            "technical_observations",
            []
        ):

            st.write("- " + observation)

    with tab4:

        st.subheader("Assessment limitations")

        for limitation in result.get(
            "limitations",
            []
        ):

            st.write("- " + limitation)

        st.write(
            "- Only eight labelled recordings "
            "were available for development."
        )

        st.write(
            "- The latest hybrid experiment "
            "correctly classified one of four "
            "development recordings."
        )

        st.write(
            "- Multilingual transcription "
            "accuracy has not been established."
        )

        st.write(
            "- Audio and visual metrics do not "
            "directly measure teaching quality."
        )

        st.write(
            "- The assessment may miss important "
            "behaviours outside sampled sections."
        )


    st.subheader("Download assessment report")
    st.caption("Summary exports exclude free-text teaching observations, participant names in those observations, and original recordings. Keep all results private.")
    report = {key: result[key] for key in ("classification", "overall_score", "evidence_coverage", "scores", "model", "raw_observation_count", "rejected_observation_count", "technical_observations", "limitations", "audio_metrics", "video_metrics", "transcription", "total_processing_seconds") if key in result}
    report["experimental"] = True
    report["development_accuracy"] = "1/4; not independent validation"
    d1, d2 = st.columns(2)
    d1.download_button("Download JSON summary", json.dumps(report, indent=2, ensure_ascii=False), "class_summary.json", "application/json", width="stretch")
    try:
        pdf = build_pdf(report)
        d2.download_button("Download PDF summary", pdf, "class_summary.pdf", "application/pdf", width="stretch")
    except ImportError:
        d2.info("Install reportlab to enable PDF reports.")
    except Exception:
        d2.warning("PDF generation failed. JSON remains available.")
    if st.checkbox("Include private teaching observations in JSON export (may contain names)"):
        st.warning("Only export if authorised. Review and redact before sharing.")
        private_report = dict(report)
        for key in ("observations", "strengths", "improvements"):
            private_report[key] = result.get(key, [])
        st.download_button("Download private detailed JSON", json.dumps(private_report, indent=2, ensure_ascii=False), "Humanti AI_private_report.json", "application/json")


st.divider()

st.caption(
    " HUMANITI AI PROJECT "
    "| Experimental Research Prototype"
)
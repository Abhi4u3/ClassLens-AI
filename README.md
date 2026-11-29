# HUMANITY — Intelligent Classroom Quality Assessment

An experimental multimodal AI system developed for the HUMANITI AI 24-Hour Build Challenge.

## Project Overview

ClassLens AI analyses classroom video recordings to generate provisional teaching-quality assessments, timestamped observations, actionable recommendations and technical-quality metrics.

The system evaluates recordings across four quality categories:

- Excellent
- Good
- Average
- Poor

When sufficient evidence is unavailable, the system can withhold classification.

## Key Features

- Interactive Streamlit dashboard
- MP4, MKV and MOV video upload
- Automatic speech transcription
- Local large language model inference
- Evidence-based teaching assessment
- Timestamped classroom observations
- Actionable improvement recommendations
- Audio and visual quality analysis
- PDF and JSON report generation
- Evidence coverage measurement
- Password-protected remote demonstration

## System Architecture

```mermaid
flowchart TD
    A[Classroom Video Upload] --> B[Processing Pipeline]
    B --> C[Faster Whisper Transcription]
    B --> D[Audio Analysis]
    B --> E[Video Analysis]
    C --> F[Transcript Window Sampling]
    F --> G[Ollama - Gemma 3 4B]
    G --> H[Evidence Validation and Filtering]
    H --> I[Weighted Teaching Assessment]
    D --> J[Technical Quality Metrics]
    E --> J
    I --> K[Streamlit Dashboard]
    J --> K
    K --> L[PDF and JSON Reports]
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.10 | Core programming language |
| Streamlit | Interactive frontend |
| Faster Whisper | Automatic speech recognition |
| Ollama | Local LLM inference |
| Gemma 3 4B | Final experimental assessment model |
| Qwen 2.5 3B | Alternative model experimentation |
| Llama 3 | Comparative experimentation |
| OpenCV | Video feature extraction |
| FFmpeg | Audio extraction |
| NumPy and Pandas | Numerical and data processing |
| Scikit-learn | Baseline classification experiments |
| Plotly | Interactive visualisations |
| ReportLab | PDF report generation |
| ngrok | Remote demonstration tunnel |

## Assessment Methodology

The final prototype evaluates five teaching-quality dimensions.

| Dimension | Relative Weight |
|---|---:|
| Student engagement and individual attention | 25 |
| Rapport and inclusion | 20 |
| Communication and delivery | 20 |
| Lesson structure | 15 |
| Closure and homework | 10 |

Scores are normalised using the available evidence. Audio and visual quality indicators are reported separately rather than being treated as direct measures of teaching effectiveness.

The rubric is an experimental design informed by the supplied feedback, not an officially validated assessment standard.

## Processing Workflow

1. Accept an authorised classroom recording.
2. Transcribe speech using Faster Whisper.
3. Extract audio and visual quality indicators.
4. Sample transcript windows across different lesson stages.
5. Evaluate teaching behaviours using a local language model.
6. Validate evidence references and filter generic observations.
7. Calculate provisional weighted scores and evidence coverage.
8. Generate timestamped observations and improvement recommendations.
9. Display results and provide downloadable reports.

## Dataset Exploration

The supplied dataset contained 12 classroom recordings with corresponding transcripts.

Eight recordings from four teaching-quality categories were used for labelled experiments. Demo and technical-quality recordings were retained separately because they did not directly correspond to the four target labels.

Confidential recordings, transcripts, feedback documents and derived model artifacts are excluded from this repository.

## Experiments and Problem-Solving

Several approaches were investigated during development.

### Traditional Machine Learning

Audio, video and transcript features were extracted and evaluated using:

- Logistic Regression
- K-Nearest Neighbours
- Random Forest
- Dummy classifier baseline

Leave-One-Group-Out evaluation was used to reduce leakage between recordings belonging to the same classroom batch.

### Direct LLM Scoring

Qwen, Gemma and Llama were tested for direct numerical assessment. The models demonstrated poor score calibration and a tendency to assign similar classifications.

### Evidence-Based Assessment

A structured behavioural assessment approach was introduced to improve interpretability and reduce unsupported observations.

### Hybrid Assessment

The final prototype combines:

- Local speech transcription
- Criterion-specific LLM assessment
- Transcript evidence validation
- Observation filtering
- Weighted rubric aggregation
- Separate technical-quality reporting

This approach was selected for its inspectability and actionable feedback, not because it demonstrated superior classification accuracy.

## Experimental Results

| Experiment | Observed Result |
|---|---|
| Dataset feature extraction | 12/12 recordings processed |
| Dummy classifier | 12.5% accuracy |
| Logistic Regression | 0% accuracy |
| K-Nearest Neighbours | 0% accuracy |
| Random Forest | 0% accuracy |
| Final filtered hybrid development test | 25% accuracy (1/4 recordings) |
| Mean rubric evidence coverage in final development test | 86.11% |
| Observation filtering | 87 of 135 candidate observations rejected |
| Local end-to-end video processing | Successful |
| Local PDF report generation | Successful |

These results are exploratory. The small dataset and repeated development experiments do not support a reliable estimate of generalisation performance.

Evidence coverage indicates how much of the assessment rubric was supported by retained observations. It is not a statistical confidence score.

## Installation

### Prerequisites

- Python 3.10
- Git
- FFmpeg available on PATH
- Ollama installed and running
- Approximately 16 GB RAM recommended

### Windows Setup

Clone the repository and open the project directory.

Create a virtual environment:

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Create the environment configuration:

```powershell
Copy-Item .env.example .env
```

Download the final assessment model:

```powershell
ollama pull gemma3:4b
```

Ensure Ollama is running locally.

Faster Whisper downloads its transcription model on first use.

### Run the Application

```powershell
python -m streamlit run app.py
```

Open:

http://127.0.0.1:8501

CPU inference is supported. CUDA transcription requires compatible NVIDIA runtime libraries.

## Project Structure

```text
ClassLens-AI/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── .streamlit/
│   └── config.toml
├── src/
│   ├── assessment_engine.py
│   ├── audio_analyzer.py
│   ├── evidence_engine.py
│   ├── hybrid_engine.py
│   ├── pipeline.py
│   ├── rubric.py
│   ├── transcript_analyzer.py
│   ├── transcription.py
│   └── video_analyzer.py
└── scripts/
    └── Development and evaluation experiments
```

Dataset-dependent experiments require separately authorised access to the original dataset.

## Privacy and Security

- AI inference is performed locally on the host machine.
- Confidential dataset files are excluded from version control.
- Credentials and environment secrets are excluded from version control.
- Temporary uploaded video files are removed after processing under normal application execution.
- Default report exports minimise disclosure of classroom content.
- Remote access is password-protected.

The demonstration uses an ngrok HTTPS tunnel, which introduces a third-party network service. Confidential recordings must not be transmitted through this service without appropriate authorisation.

## Deployment

The demonstration application is hosted on a local machine and exposed through a password-protected ngrok HTTPS tunnel.

The host machine, internet connection, Streamlit server, Ollama service and ngrok tunnel must remain available during evaluation.

The demonstration URL and access credentials are provided privately to authorised evaluators.

## Known Limitations

- Very limited labelled training and evaluation data.
- Low observed classification accuracy.
- Potential transcription errors in multilingual classrooms.
- No reliable teacher/student speaker diarisation.
- Language models may misinterpret valid transcript evidence.
- Transcript sampling can miss important classroom events.
- Audio silence does not necessarily indicate poor teaching.
- Video brightness and sharpness do not directly measure engagement.
- Processing long recordings may take several minutes.
- Remote availability depends on the local host.
- Remote upload limits and processing performance require further validation.

The system is an experimental decision-support prototype and should not be used as the sole basis for evaluating teachers.

## Future Improvements

- Larger and more diverse labelled datasets
- Teacher/student speaker diarisation
- Multilingual assessment improvements
- Better semantic evidence verification
- Human-reviewed rubric calibration
- Independent held-out evaluation
- Improved long-video processing
- Authorised persistent cloud deployment

## AI-Assisted Development

ChatGPT was used throughout development for architecture planning, implementation assistance, debugging, experimental design, model comparison and documentation.

Multiple unsuccessful approaches were investigated and retained as part of the development process.

## Acknowledgement

Developed as an individual submission for the HUMANITI AI 24-Hour Build Challenge.

All supplied classroom materials remain confidential and are not redistributed with this repository.
"""Standalone Gradio demo for Student Placement Prediction.

Run locally from the repository root:
    python app/app.py

Opens at http://127.0.0.1:7860. Fits the lightweight `scikit-learn` Pipeline
(DecisionTreeClassifier, max_depth=4) on startup in under 0.1 seconds, so no
serialized .pkl model file is required.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "CollegePlacement.csv"
FEATURE_COLS = [
    "IQ",
    "Prev_Sem_Result",
    "CGPA",
    "Academic_Performance",
    "Internship_Experience",
    "Extra_Curricular_Score",
    "Communication_Skills",
    "Projects_Completed",
]
NUMERIC_COLS = [c for c in FEATURE_COLS if c != "Internship_Experience"]
CAT_COLS = ["Internship_Experience"]

_PIPELINE = None


def train_pipeline(csv_path: Path = DATA_PATH) -> Pipeline:
    """Load dataset, clip CGPA to [0, 10], and fit the depth-4 Decision Tree pipeline."""
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS].copy()
    X["CGPA"] = X["CGPA"].clip(0.0, 10.0)
    y = (df["Placement"] == "Yes").astype(int)

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
        ]
    )
    pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", DecisionTreeClassifier(max_depth=4, random_state=42)),
        ]
    )
    pipe.fit(X, y)
    return pipe


def get_pipeline() -> Pipeline:
    """Lazy-load and cache the fitted pipeline."""
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = train_pipeline()
    return _PIPELINE


def predict_placement(
    iq: float,
    prev_sem_result: float,
    cgpa: float,
    academic_performance: int,
    internship_experience: str,
    extra_curricular_score: int,
    communication_skills: int,
    projects_completed: int,
    pipeline: Pipeline | None = None,
) -> tuple[str, str]:
    """Return (prediction_label, explanation) for one student profile."""
    pipe = pipeline or get_pipeline()
    clipped_cgpa = max(0.0, min(10.0, float(cgpa)))

    row = pd.DataFrame(
        [
            {
                "IQ": float(iq),
                "Prev_Sem_Result": float(prev_sem_result),
                "CGPA": clipped_cgpa,
                "Academic_Performance": int(academic_performance),
                "Internship_Experience": str(internship_experience),
                "Extra_Curricular_Score": int(extra_curricular_score),
                "Communication_Skills": int(communication_skills),
                "Projects_Completed": int(projects_completed),
            }
        ],
        columns=FEATURE_COLS,
    )

    pred = int(pipe.predict(row)[0])
    prob = float(pipe.predict_proba(row)[0][1])
    label = f"Placed (probability: {prob:.1%})" if pred == 1 else f"Not Placed (probability: {prob:.1%})"

    checks = [
        ("IQ > 110", float(iq) > 110),
        ("CGPA > 8.0", clipped_cgpa > 8.0),
        ("Communication Skills >= 8", int(communication_skills) >= 8),
        ("Projects Completed >= 2", int(projects_completed) >= 2),
    ]
    met = sum(ok for _, ok in checks)
    lines = [f"Key dataset thresholds met: {met} / 4 (needs at least 3 of 4)"]
    for name, ok in checks:
        lines.append(f"  - {name}: {'PASS' if ok else 'MISS'}")
    if float(cgpa) > 10.0:
        lines.append(f"Note: CGPA input ({cgpa:.2f}) was clipped to the valid [0, 10] upper bound (10.00).")
    lines.append("Disclaimer: Trained on Kaggle's synthetic CollegePlacement.csv dataset for demonstration only.")

    return label, "\n".join(lines)


def build_interface():
    """Construct the Gradio interface (imported lazily so core logic stays testable offline)."""
    import gradio as gr

    get_pipeline()

    return gr.Interface(
        fn=predict_placement,
        inputs=[
            gr.Slider(minimum=40, maximum=160, step=1, value=115, label="IQ"),
            gr.Slider(minimum=5.0, maximum=10.0, step=0.01, value=8.2, label="Previous Semester Result (0-10)"),
            gr.Slider(minimum=0.0, maximum=10.0, step=0.01, value=8.5, label="CGPA (0-10)"),
            gr.Slider(minimum=1, maximum=10, step=1, value=6, label="Academic Performance (1-10)"),
            gr.Dropdown(choices=["No", "Yes"], value="No", label="Internship Experience"),
            gr.Slider(minimum=0, maximum=10, step=1, value=5, label="Extra Curricular Score (0-10)"),
            gr.Slider(minimum=1, maximum=10, step=1, value=8, label="Communication Skills (1-10)"),
            gr.Slider(minimum=0, maximum=5, step=1, value=3, label="Projects Completed (0-5)"),
        ],
        outputs=[
            gr.Textbox(label="Prediction"),
            gr.Textbox(label="Rule Breakdown & Notes", lines=8),
        ],
        title="Student Placement Prediction",
        description=(
            "Interactive demo using the Decision Tree (depth=4) pipeline trained on "
            "Kaggle's CollegePlacement.csv dataset (CGPA clipped to [0, 10])."
        ),
    )


if __name__ == "__main__":
    demo = build_interface()
    demo.launch(server_name="127.0.0.1", server_port=7860)

"""LLM interpretation engine with a realistic offline mock fallback.

If ``OPENAI_API_KEY`` is set, the generated interpretation comes from an OpenAI
chat model grounded in the retrieved guideline passages. Without a key (or if
the API call fails) a deterministic, template-based interpretation is produced
so the whole system still demos cleanly offline.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
MAX_TOKENS = 500

# How the mock engine phrases next steps for each kind of cytologic result.
SEVERITY_GUIDANCE: dict[str, tuple[str, list[str]]] = {
    "normal": (
        "No cytologic abnormality is suggested by this model output.",
        [
            "Continue routine age-appropriate screening (HPV-based testing or cytology) according to local guidelines.",
            "Ensure the previous screening history and HPV status are reviewed before closing the episode.",
        ],
    ),
    "lsil": (
        "A low-grade squamous abnormality is suggested; most such lesions reflect transient HPV infection and regress.",
        [
            "Correlate with HPV triage results and the patient's screening history.",
            "Colposcopy is generally recommended for adults; in selected younger patients surveillance at 12 months is acceptable.",
            "Repeat HPV-based testing or cytology at 12 months if colposcopy is deferred.",
        ],
    ),
    "asc-us": (
        "Atypical squamous cells of undetermined significance are suggested; most cases are benign or transient HPV change.",
        [
            "Reflex high-risk HPV testing is the preferred triage when available.",
            "Colposcopy if HPV is positive; return to routine screening if HPV is negative.",
        ],
    ),
    "asc-h": (
        "A high-grade lesion cannot be excluded; this category carries a substantial risk of biopsy-confirmed CIN2+.",
        [
            "Refer for colposcopy with directed biopsies and endocervical sampling, irrespective of HPV result.",
            "Excision is indicated if HSIL is confirmed or colposcopy is inadequate.",
        ],
    ),
    "hsil": (
        "A high-grade squamous intraepithelial lesion is suggested, usually corresponding to histologic CIN2 or CIN3.",
        [
            "Refer for colposcopy with directed biopsy; expedited excisional treatment (LLETZ/LEEP or cone biopsy) is acceptable when the colposcopic impression is high grade.",
            "Ensure timely follow-up: untreated HSIL carries a real risk of progression to invasive carcinoma.",
        ],
    ),
    "agc": (
        "A glandular abnormality is suggested, which carries a higher risk of significant neoplasia including adenocarcinoma in situ.",
        [
            "Evaluate with colposcopy, endocervical sampling and endometrial sampling (especially if aged 35+ or abnormal uterine bleeding).",
            "Treat any confirmed pre-invasive or invasive lesion according to local gynaecologic oncology guidance.",
        ],
    ),
    "carcinoma": (
        "Findings compatible with invasive carcinoma are suggested.",
        [
            "Arrange urgent colposcopic assessment and biopsy for histologic confirmation and staging without delay.",
            "Refer to a gynaecologic oncology service.",
        ],
    ),
    "default": (
        "The model output should be interpreted together with the clinical context.",
        [
            "Verify the result with a qualified cytopathologist or colposcopist.",
            "Follow local management guidelines based on the final reporting category and HPV status.",
        ],
    ),
}

KEYWORD_CATEGORIES = [
    ("carcinoma", "carcinoma"),
    ("cancer", "carcinoma"),
    ("malignant", "carcinoma"),
    ("hsil", "hsil"),
    ("cin2", "hsil"),
    ("cin3", "hsil"),
    ("asc-h", "asc-h"),
    ("asc_h", "asc-h"),
    ("ascus", "asc-us"),
    ("asc-us", "asc-us"),
    ("lsil", "lsil"),
    ("cin1", "lsil"),
    ("agc", "agc"),
    ("glandular", "agc"),
    ("normal", "normal"),
    ("negative", "normal"),
    ("nilm", "normal"),
]


def interpretation_category(label: str) -> str:
    """Map a class label to a management category used by the mock engine."""
    lowered = label.lower()
    for token, category in KEYWORD_CATEGORIES:
        if token in lowered:
            return category
    return "default"


def _mock_interpretation(
    label: str,
    confidence: float,
    probabilities: dict[str, float],
    guidelines: list[dict],
    gradcam: dict | None,
    mode: str,
) -> str:
    category = interpretation_category(label)
    headline, steps = SEVERITY_GUIDANCE[category]
    confidence_pct = f"{confidence * 100:.1f}%"

    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    runner_up = ""
    if len(ranked) > 1:
        runner_up = (
            f" The next most likely class is {ranked[1][0]} at {ranked[1][1] * 100:.1f}%."
        )

    lines = [
        f"FINDING: The model classifies this cytology image as {label} with "
        f"{confidence_pct} confidence ({'demo mode - untrained model' if mode == 'demo' else 'trained model'}).{runner_up}",
        "",
        f"INTERPRETATION: {headline} This is a decision-support output, not a cytologic diagnosis.",
        "",
    ]

    if gradcam and gradcam.get("summary"):
        lines.append(
            f"VISUAL EVIDENCE: {gradcam['summary']} The Grad-CAM overlay highlights the "
            "image region that most strongly influenced the prediction; it is a coarse "
            "localisation cue, not a region-level diagnosis."
        )
    else:
        lines.append(
            "VISUAL EVIDENCE: Grad-CAM was not available for this request."
        )
    lines.append("")

    if guidelines:
        lines.append("GUIDELINE CONTEXT (retrieved passages):")
        for item in guidelines[:3]:
            lines.append(f"- {item['title']} [{item['source']}]")
        lines.append(
            "In practice, the final management decision should follow the current local "
            "guideline and the treating clinician's assessment. The passages above are "
            "paraphrased summaries for orientation."
        )
    else:
        lines.append(
            "GUIDELINE CONTEXT: No matching passages were retrieved; review local guidance directly."
        )
    lines.append("")

    lines.append("SUGGESTED NEXT STEPS:")
    for step in steps:
        lines.append(f"- {step}")
    lines.append("")

    if mode == "demo":
        lines.append(
            "LIMITATIONS: This response was generated in offline demonstration mode with a "
            "randomly initialised network, so the label and confidence are not clinically "
            "meaningful. Every result requires review by a qualified professional."
        )
    else:
        lines.append(
            "LIMITATIONS: AI outputs require review by a qualified cytopathologist; poor "
            "sample quality, staining differences or out-of-distribution images can reduce "
            "accuracy and confidence should not be over-interpreted."
        )

    return "\n".join(lines)


def _build_prompt(
    label: str,
    confidence: float,
    probabilities: dict[str, float],
    guidelines: list[dict],
    gradcam: dict | None,
    mode: str,
) -> str:
    context_lines = [
        f"- {item['title']}: {item['snippet']}" for item in guidelines[:3]
    ] or ["- (no passages retrieved)"]
    prob_lines = [f"- {name}: {value * 100:.1f}%" for name, value in sorted(
        probabilities.items(), key=lambda item: item[1], reverse=True)[:4]]
    gradcam_text = gradcam.get("summary") if gradcam else "not available"
    return (
        "You are a clinical decision-support assistant for cervical cancer screening. "
        "Write a concise, structured interpretation for a clinician based ONLY on the "
        "model output and retrieved guideline passages below. Do not invent facts, do "
        "not give a definitive diagnosis, and remind the reader that the result needs "
        "professional review.\n\n"
        f"Model mode: {mode}\n"
        f"Predicted class: {label}\n"
        f"Confidence: {confidence * 100:.1f}%\n"
        "Class probabilities:\n" + "\n".join(prob_lines) + "\n\n"
        f"Grad-CAM localisation note: {gradcam_text}\n\n"
        "Retrieved guideline passages:\n" + "\n".join(context_lines) + "\n\n"
        "Use this structure: FINDING, VISUAL EVIDENCE, GUIDELINE CONTEXT, SUGGESTED NEXT STEPS, LIMITATIONS."
    )


def _openai_interpretation(prompt: str) -> str:
    from openai import OpenAI

    model = os.environ.get("OPENAI_MODEL", DEFAULT_CHAT_MODEL)
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You explain cervical cytology AI predictions to clinicians in clear, "
                    "calm language. You never claim to replace a cytopathologist."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=MAX_TOKENS,
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Empty response from chat model.")
    return content.strip()


def generate_interpretation(
    label: str,
    confidence: float,
    probabilities: dict[str, float],
    guidelines: list[dict],
    gradcam: dict | None = None,
    mode: str = "demo",
) -> dict:
    """Return ``{"generated_by": ..., "text": ...}``.

    Uses OpenAI when ``OPENAI_API_KEY`` is set; on any error falls back to the
    deterministic mock generator and reports that in ``generated_by``.
    """
    if os.environ.get("OPENAI_API_KEY"):
        model = os.environ.get("OPENAI_MODEL", DEFAULT_CHAT_MODEL)
        try:
            prompt = _build_prompt(label, confidence, probabilities, guidelines, gradcam, mode)
            text = _openai_interpretation(prompt)
            return {"generated_by": f"openai:{model}", "text": text}
        except Exception as exc:
            logger.warning("OpenAI interpretation failed (%s); using mock generator.", exc)

    return {
        "generated_by": "mock",
        "text": _mock_interpretation(label, confidence, probabilities, guidelines, gradcam, mode),
    }

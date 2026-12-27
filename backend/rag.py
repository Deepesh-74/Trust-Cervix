"""Knowledge base and FAISS retrieval for clinical context.

The knowledge base contains short, plainly worded summaries of widely used
cervical screening guidance (WHO, ACS, Bethesda, ASCCP, FIGO/WHO tumour
classification). They are paraphrased summaries, not verbatim quotes.

Two embedding backends are supported:
- OpenAI ``text-embedding-3-small`` when ``OPENAI_API_KEY`` is set;
- an offline TF-IDF vectoriser (default), so retrieval works without network.
Both produce dense vectors indexed with FAISS ``IndexFlatIP`` (cosine).
"""

from __future__ import annotations

import logging
import os

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .utils import SEED

logger = logging.getLogger(__name__)

OPENAI_EMBEDDING_MODEL = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

KB_DOCUMENTS: list[dict] = [
    {
        "id": "who-screening",
        "title": "WHO screening intervals (2021 guideline summary)",
        "source": "Summary of WHO guideline for screening and treatment of cervical pre-cancer lesions, 2021",
        "keywords": ["screening", "who", "age", "interval", "hpv", "general population"],
        "text": (
            "In the general population, WHO recommends high-risk HPV DNA testing as the "
            "primary screening method, starting at age 30 and repeated every 5 to 10 years "
            "when the test is negative. For women aged 25 to 29, screening every 3 to 5 "
            "years is suggested where resources allow. Screening should continue until at "
            "least age 50, and women living with HIV need more frequent screening starting "
            "earlier."
        ),
    },
    {
        "id": "acs-screening",
        "title": "American Cancer Society screening recommendations (2020 summary)",
        "source": "Summary of ACS cervical cancer screening guideline, 2020",
        "keywords": ["screening", "age", "hpv", "cytology", "co-testing", "stop screening"],
        "text": (
            "The ACS recommends starting cervical screening at age 25. Primary HPV testing "
            "every 5 years is preferred; co-testing with HPV and cytology every 5 years or "
            "cytology alone every 3 years are acceptable alternatives. Screening may stop "
            "at age 65 if the last three cytology results or last two HPV-based results "
            "were negative in the preceding 10 years, with the most recent test within the "
            "last 5 years."
        ),
    },
    {
        "id": "bethesda-terminology",
        "title": "Bethesda System reporting categories (2014 summary)",
        "source": "Summary of The Bethesda System for Reporting Cervical Cytology, 2014",
        "keywords": ["bethesda", "nil m", "asc-us", "asc-h", "lsil", "hsil", "agc", "terminology"],
        "text": (
            "The Bethesda System standardises cervical cytology reports: negative for "
            "intraepithelial lesion or malignancy (NILM), atypical squamous cells of "
            "undetermined significance (ASC-US), atypical squamous cells cannot exclude "
            "HSIL (ASC-H), low-grade squamous intraepithelial lesion (LSIL), high-grade "
            "squamous intraepithelial lesion (HSIL), atypical glandular cells (AGC), "
            "endocervical adenocarcinoma in situ (AIS), and carcinoma. The two-tier "
            "squamous system groups changes by biological risk of progression."
        ),
    },
    {
        "id": "asc-us",
        "title": "ASC-US: meaning and triage",
        "source": "Summary of Bethesda System and ASCCP management guidance",
        "keywords": ["asc-us", "atypical squamous cells", "triage", "hpv testing", "colposcopy"],
        "text": (
            "ASC-US is the most common cytologic abnormality. Most ASC-US reflects "
            "transient HPV infection or reactive change, but roughly 5 to 10 percent of "
            "cases hide HSIL or worse. Reflex HPV testing is the preferred triage: a "
            "positive high-risk HPV result leads to colposcopy, while a negative result "
            "allows return to routine screening. In young women, repeat cytology at 12 "
            "months is an alternative."
        ),
    },
    {
        "id": "asc-h",
        "title": "ASC-H: high-grade cannot be excluded",
        "source": "Summary of Bethesda System and ASCCP management guidance",
        "keywords": ["asc-h", "high-grade", "colposcopy", "biopsy", "endocervical sampling"],
        "text": (
            "ASC-H carries a substantial risk of biopsy-confirmed CIN2 or worse (roughly "
            "20 to 40 percent) and is managed the same way as HSIL: colposcopy with "
            "directed biopsies and endocervical sampling, regardless of HPV result. If "
            "colposcopy is inadequate or HSIL is confirmed histologically, excision is "
            "usually indicated."
        ),
    },
    {
        "id": "lsil",
        "title": "LSIL: features, natural history and follow-up",
        "source": "Summary of Bethesda System and ASCCP management guidance",
        "keywords": ["lsil", "low-grade", "cin1", "koilocyte", "regression", "colposcopy"],
        "text": (
            "LSIL is a cytologic diagnosis reflecting productive HPV infection and "
            "corresponds most often to CIN1. Most LSIL lesions regress spontaneously, "
            "especially in women under 25, but around 10 to 15 percent coexist with "
            "CIN2 or worse. Colposcopy is recommended for most adults; surveillance "
            "with repeat HPV testing or cytology at 12 months is a reasonable option "
            "where colposcopy is not preferred."
        ),
    },
    {
        "id": "hsil",
        "title": "HSIL: significance and management",
        "source": "Summary of Bethesda System and ASCCP risk-based management guidelines",
        "keywords": ["hsil", "high-grade", "cin2", "cin3", "excision", "colposcopy", "treatment"],
        "text": (
            "HSIL indicates a high-grade squamous intraepithelial lesion, usually "
            "corresponding to histologic CIN2 or CIN3. It carries a significant risk of "
            "progression to invasive carcinoma if untreated. Standard management is "
            "colposcopy with directed biopsy; confirmed CIN2 or CIN3 is treated by "
            "excisional procedures such as LLETZ/LEEP or cold-knife conisation. "
            "Expedited treatment is acceptable when cytology shows HSIL and the "
            "colposcopic impression is high grade."
        ),
    },
    {
        "id": "agc",
        "title": "Atypical glandular cells (AGC)",
        "source": "Summary of Bethesda System and ASCCP management guidance",
        "keywords": ["agc", "glandular", "endometrium", "adenocarcinoma", "endocervical"],
        "text": (
            "AGC refers to glandular cells that show atypia; it is uncommon but carries "
            "a high risk of clinically significant disease, including HSIL, "
            "adenocarcinoma in situ and endometrial or cervical adenocarcinoma. "
            "Evaluation usually includes colposcopy, endocervical sampling and "
            "endometrial sampling, particularly in women aged 35 or older or with "
            "abnormal uterine bleeding."
        ),
    },
    {
        "id": "cytomorphology",
        "title": "Cytomorphology: normal, LSIL and HSIL",
        "source": "Summary of Bethesda System atlas descriptions",
        "keywords": ["morphology", "nucleus", "nuclear ratio", "hyperchromasia", "koilocytes", "chromatin"],
        "text": (
            "Normal squamous cells have small uniform nuclei, low nuclear-to-cytoplasmic "
            "ratio and abundant pale cytoplasm. LSIL shows koilocytes with perinuclear "
            "clear halos, mild nuclear enlargement (about three times an intermediate "
            "cell nucleus), binucleation and coarse but even chromatin. HSIL shows "
            "markedly increased nuclear-to-cytoplasmic ratio, hyperchromatic nuclei with "
            "irregular contours and notches, and scant cytoplasm; nucleoli are usually "
            "inconspicuous and background may show tumour diathesis."
        ),
    },
    {
        "id": "carcinoma-features",
        "title": "Cytologic clues of invasive squamous carcinoma",
        "source": "Summary of WHO classification of tumours and Bethesda System",
        "keywords": ["carcinoma", "invasive", "malignancy", "tumour diathesis", "necrosis", "pleomorphism"],
        "text": (
            "Invasive squamous cell carcinoma typically shows markedly pleomorphic "
            "malignant cells, coarse irregular chromatin, macronucleoli, bizarre shapes "
            "and occasional keratinised forms. A necrotic, blood-stained background "
            "with tumour diathesis or a diathesis-like granular proteinaceous "
            "background supports invasion. Any such finding requires urgent "
            "colposcopic assessment and biopsy for histologic confirmation and staging."
        ),
    },
    {
        "id": "cin-grading",
        "title": "Histologic grading: CIN1, CIN2, CIN3",
        "source": "Summary of WHO classification of female genital tumours, 2020",
        "keywords": ["cin", "cin1", "cin2", "cin3", "dysplasia", "histology", "progression"],
        "text": (
            "Cervical intraepithelial neoplasia is graded by the proportion of the "
            "epithelium replaced by immature atypical cells: CIN1 involves the lower "
            "third, CIN2 the middle third and CIN3 more than two thirds or the full "
            "thickness. CIN2 and CIN3 are grouped as HSIL in the two-tier system. "
            "Untreated CIN2 and CIN3 carry a small but real risk of progressing to "
            "invasive cancer over years to decades, which is why excision or close "
            "surveillance is recommended."
        ),
    },
    {
        "id": "hpv-oncogenesis",
        "title": "High-risk HPV and carcinogenesis",
        "source": "Summary of IARC and WHO cervical cancer biology",
        "keywords": ["hpv", "16", "18", "e6", "e7", "p53", "rb", "oncogene"],
        "text": (
            "Persistent infection with high-risk HPV types (notably 16, 18, 31, 33, 45, "
            "52 and 58) is the necessary cause of nearly all cervical cancers. Viral E6 "
            "and E7 proteins inactivate the tumour suppressors p53 and retinoblastoma "
            "protein, driving uncontrolled proliferation and genomic instability. HPV16 "
            "and HPV18 account for roughly 70 percent of invasive cervical cancers."
        ),
    },
    {
        "id": "colposcopy",
        "title": "Colposcopy and biopsy principles",
        "source": "Summary of WHO and ASCCP colposcopy guidance",
        "keywords": ["colposcopy", "acetic acid", "acetowhite", "punctation", "mosaicism", "biopsy"],
        "text": (
            "Colposcopy after application of 3 to 5 percent acetic acid evaluates "
            "acetowhite change, punctation, mosaicism and atypical vessels at the "
            "transformation zone. Biopsy should target the most severe-appearing area; "
            "endocervical sampling is added when the transformation zone is not fully "
            "visible or cytology suggests a high-grade or glandular lesion. Colposcopic "
            "impression guides excisional treatment."
        ),
    },
    {
        "id": "screening-performance",
        "title": "Cytology vs HPV test performance",
        "source": "Summary of WHO 2021 screening guideline evidence review",
        "keywords": ["sensitivity", "specificity", "cytology", "hpv test", "false negative"],
        "text": (
            "A single cytology test has moderate sensitivity (about 50 to 70 percent) "
            "for CIN2 or worse but high specificity, so regular repeats are important. "
            "High-risk HPV testing is markedly more sensitive (over 90 percent) but less "
            "specific, because many transient infections clear on their own. "
            "Adequate sample quality, including transformation-zone cells, and "
            "screening history determine how a result should be interpreted."
        ),
    },
    {
        "id": "post-treatment",
        "title": "Follow-up after excisional treatment",
        "source": "Summary of ASCCP risk-based management and WHO guidance",
        "keywords": ["follow-up", "post-treatment", "recurrence", "excision", "surveillance", "hpv test"],
        "text": (
            "After excisional treatment for CIN2 or CIN3, women remain at increased "
            "risk of recurrence or a new lesion and should have HPV-based testing at 6 "
            "months, then continued surveillance for at least 20 years. Positive "
            "high-risk HPV testing or abnormal cytology post-treatment warrants "
            "colposcopy. Endometrial and endocervical glandular lesions need additional "
            "evaluation as recommended."
        ),
    },
    {
        "id": "hpv-vaccination",
        "title": "HPV vaccination and screening",
        "source": "Summary of WHO position paper on HPV vaccines",
        "keywords": ["vaccine", "vaccination", "prevention", "primary prevention"],
        "text": (
            "Prophylactic HPV vaccines (bivalent, quadrivalent and 9-valent) prevent "
            "infection with the covered high-risk types and substantially reduce "
            "cervical cancer incidence. WHO recommends one or two doses for girls aged "
            "9 to 14 for primary prevention. Vaccinated women still need cervical "
            "screening because vaccines do not cover every oncogenic type and do not "
            "treat existing infection."
        ),
    },
    {
        "id": "ai-limitations",
        "title": "Limitations of AI decision support in cytology",
        "source": "General clinical AI safety guidance (paraphrased)",
        "keywords": ["ai", "limitation", "explainability", "grad-cam", "domain shift", "quality"],
        "text": (
            "AI systems are decision-support tools, not diagnoses. Grad-CAM maps are "
            "coarse low-resolution localisation cues that highlight regions the model "
            "found influential, not a cytopathologist's interpretation. Performance "
            "depends on sample quality, staining and scanner characteristics, and can "
            "drop when applied to images from a different source than the training "
            "data. Every prediction should be verified by a qualified professional, "
            "and a low-confidence or out-of-distribution result should escalate to "
            "pathologist review."
        ),
    },
]


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class KnowledgeBase:
    """Embedding + FAISS index over :data:`KB_DOCUMENTS`."""

    def __init__(self, documents: list[dict] | None = None, k_default: int = 3):
        self.documents = list(documents or KB_DOCUMENTS)
        self.k_default = k_default
        self.backend = "tfidf"
        self.dimension = 0
        self.index: faiss.IndexFlatIP | None = None
        self._vectors: np.ndarray | None = None
        self._openai_client = None

        if os.environ.get("OPENAI_API_KEY"):
            try:
                self._build_openai()
                return
            except Exception as exc:  # offline, bad key, rate limit...
                logger.warning(
                    "OpenAI embeddings unavailable (%s); falling back to offline TF-IDF retrieval.",
                    exc,
                )
        self._build_tfidf()

    # -- construction -----------------------------------------------------
    def _text_for(self, doc: dict) -> str:
        keywords = " ".join(doc.get("keywords", []))
        return f"{doc['title']}. {keywords}. {doc['text']}"

    def _build_tfidf(self) -> None:
        self._texts = [self._text_for(doc) for doc in self.documents]
        self._vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        tfidf = self._vectorizer.fit_transform(self._texts)
        self._vectors = _normalise_rows(tfidf.toarray())
        self.dimension = int(self._vectors.shape[1])
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(np.ascontiguousarray(self._vectors))
        self.backend = "tfidf"
        self._openai_client = None

    def _build_openai(self) -> None:
        from openai import OpenAI

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        texts = [self._text_for(doc) for doc in self.documents]
        response = client.embeddings.create(model=OPENAI_EMBEDDING_MODEL, input=texts)
        vectors = _normalise_rows([item.embedding for item in response.data])
        self._vectors = vectors
        self.dimension = int(vectors.shape[1])
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(np.ascontiguousarray(vectors))
        self.backend = f"openai:{OPENAI_EMBEDDING_MODEL}"
        self._openai_client = client

    # -- querying ---------------------------------------------------------
    def _embed_query(self, query: str) -> np.ndarray:
        if self._openai_client is not None:
            try:
                response = self._openai_client.embeddings.create(
                    model=OPENAI_EMBEDDING_MODEL, input=[query]
                )
                return _normalise_rows([response.data[0].embedding])
            except Exception as exc:
                logger.warning("OpenAI query embedding failed (%s); switching to TF-IDF.", exc)
                self._build_tfidf()
        vector = self._vectorizer.transform([query]).toarray()
        return _normalise_rows(vector)

    def search(self, query: str, k: int | None = None) -> list[dict]:
        k = min(max(1, k or self.k_default), len(self.documents))
        vector = self._embed_query(query)
        scores, indices = self.index.search(np.ascontiguousarray(vector), k)
        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            doc = self.documents[int(idx)]
            text = doc["text"]
            snippet = text if len(text) <= 280 else text[:277].rstrip() + "..."
            results.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "source": doc["source"],
                    "snippet": snippet,
                    "score": round(float(score), 4),
                }
            )
        return results

    def describe(self) -> dict:
        return {
            "documents": len(self.documents),
            "backend": self.backend,
            "dimension": self.dimension,
        }

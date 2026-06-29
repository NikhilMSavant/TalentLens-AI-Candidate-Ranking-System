import csv
import heapq
import json
import math
import re
from pathlib import Path

import pandas as pd
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

CANDIDATES_PATH = DATA_DIR / "candidates.jsonl"
JD_PATH = DATA_DIR / "job_description.docx"
OUTPUT_PATH = OUTPUT_DIR / "talentlens_submission.csv"

TOP_N = 100
SEMANTIC_POOL_SIZE = 3000


CORE_AI_SKILLS = {
    "python": 1.0,
    "machine learning": 1.0,
    "ml": 0.75,
    "deep learning": 0.9,
    "nlp": 1.0,
    "llm": 1.2,
    "llms": 1.2,
    "large language models": 1.2,
    "fine-tuning": 1.1,
    "rag": 1.2,
    "retrieval augmented generation": 1.2,
    "embeddings": 1.25,
    "embedding": 1.1,
    "vector search": 1.25,
    "vector database": 1.2,
    "faiss": 1.15,
    "milvus": 1.15,
    "pinecone": 1.1,
    "weaviate": 1.0,
    "semantic search": 1.2,
    "ranking": 1.2,
    "re-ranking": 1.2,
    "recommender systems": 1.0,
    "information retrieval": 1.2,
    "search relevance": 1.15,
    "pytorch": 0.9,
    "tensorflow": 0.85,
    "scikit-learn": 0.75,
    "xgboost": 0.7,
    "mlops": 1.0,
    "docker": 0.6,
    "kubernetes": 0.6,
    "fastapi": 0.6,
    "airflow": 0.5,
    "spark": 0.5,
}

EVAL_KEYWORDS = {
    "a/b testing": 1.2,
    "ab testing": 1.0,
    "offline evaluation": 1.15,
    "evaluation": 0.8,
    "benchmark": 0.7,
    "benchmarks": 0.7,
    "ndcg": 1.25,
    "mrr": 1.25,
    "map": 0.75,
    "precision@k": 1.2,
    "recall@k": 1.2,
    "feedback loop": 1.0,
    "recruiter feedback": 1.2,
    "online experiment": 1.0,
    "metrics": 0.7,
}

SHIPPER_KEYWORDS = {
    "production": 1.2,
    "deployed": 1.0,
    "deployment": 0.9,
    "shipped": 1.2,
    "owned": 0.8,
    "built": 0.5,
    "launched": 1.0,
    "scale": 0.7,
    "scalable": 0.8,
    "latency": 0.8,
    "api": 0.6,
    "backend": 0.5,
    "product": 0.9,
    "startup": 0.8,
    "founding": 0.9,
    "user feedback": 0.8,
}

NEGATIVE_KEYWORDS = {
    "pure research": 1.0,
    "academic lab": 1.0,
    "research-only": 1.0,
    "tutorial": 0.8,
    "langchain tutorial": 1.0,
    "only langchain": 1.0,
    "no production": 1.0,
    "course project": 0.6,
    "toy project": 0.8,
}


def clean_text(value):
    if value is None:
        return ""
    text = str(value).lower()
    text = re.sub(r"[^a-z0-9+#@./ -]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_number(value, default=0.0):
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def read_docx(path):
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def score_keyword_hits(text, weighted_keywords):
    text = clean_text(text)
    if not text:
        return 0.0, []

    total_weight = sum(weighted_keywords.values())
    hit_weight = 0.0
    hits = []

    for keyword, weight in weighted_keywords.items():
        if keyword in text:
            hit_weight += weight
            hits.append(keyword)

    score = hit_weight / total_weight if total_weight else 0.0
    return clamp(score), hits


def build_candidate_text(candidate):
    profile = candidate.get("profile", {})

    parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_industry", ""),
        profile.get("location", ""),
        profile.get("country", ""),
    ]

    for job in candidate.get("career_history", []):
        parts.extend(
            [
                job.get("title", ""),
                job.get("industry", ""),
                job.get("description", ""),
                job.get("company_size", ""),
            ]
        )

    for edu in candidate.get("education", []):
        parts.extend(
            [
                edu.get("degree", ""),
                edu.get("field_of_study", ""),
                edu.get("tier", ""),
            ]
        )

    for skill in candidate.get("skills", []):
        parts.append(skill.get("name", ""))

    for cert in candidate.get("certifications", []):
        if isinstance(cert, dict):
            parts.extend(str(v) for v in cert.values())
        else:
            parts.append(str(cert))

    return " ".join(str(p) for p in parts if p)


def skill_strength(candidate):
    skills = candidate.get("skills", [])

    if not skills:
        return 0.0, []

    proficiency_weight = {
        "beginner": 0.35,
        "intermediate": 0.60,
        "advanced": 0.85,
        "expert": 1.00,
    }

    total = 0.0
    matched = []

    for skill in skills:
        name = clean_text(skill.get("name", ""))
        proficiency = clean_text(skill.get("proficiency", ""))
        endorsements = safe_number(skill.get("endorsements", 0))
        duration = safe_number(skill.get("duration_months", 0))

        strength = min(
            1.0,
            proficiency_weight.get(proficiency, 0.45)
            + min(0.20, endorsements / 250)
            + min(0.20, duration / 120),
        )

        for keyword, weight in CORE_AI_SKILLS.items():
            if keyword in name or name in keyword:
                total += weight * strength
                matched.append(skill.get("name", ""))
                break

    return clamp(total / 7.0), sorted(set(matched))[:8]


def seniority_score(candidate):
    profile = candidate.get("profile", {})
    years = safe_number(profile.get("years_of_experience", 0))

    title = clean_text(
        profile.get("current_title", "") + " " + profile.get("headline", "")
    )

    if 5 <= years <= 9:
        year_score = 1.0
    elif 4 <= years < 5 or 9 < years <= 12:
        year_score = 0.75
    elif 3 <= years < 4 or 12 < years <= 15:
        year_score = 0.45
    else:
        year_score = 0.20

    title_score = 0.0

    if any(term in title for term in ["senior", "staff", "lead", "principal", "founding"]):
        title_score += 0.35

    if any(
        term in title
        for term in ["ai engineer", "ml engineer", "machine learning engineer", "nlp engineer"]
    ):
        title_score += 0.45

    if any(
        term in title
        for term in ["software engineer", "backend engineer", "data scientist", "applied scientist"]
    ):
        title_score += 0.20

    return clamp((0.65 * year_score) + (0.35 * clamp(title_score)))


def production_relevance_score(candidate_text):
    shipper_score, shipper_hits = score_keyword_hits(candidate_text, SHIPPER_KEYWORDS)
    eval_score, eval_hits = score_keyword_hits(candidate_text, EVAL_KEYWORDS)

    retrieval_score, retrieval_hits = score_keyword_hits(
        candidate_text,
        {
            "retrieval": 1.2,
            "ranking": 1.2,
            "search": 0.7,
            "embeddings": 1.2,
            "vector": 1.0,
            "rag": 1.2,
            "re-ranking": 1.2,
            "recommendation": 0.8,
            "recommender": 0.8,
        },
    )

    score = (shipper_score * 0.35) + (eval_score * 0.25) + (retrieval_score * 0.40)
    hits = sorted(set(shipper_hits + eval_hits + retrieval_hits))[:8]

    return clamp(score), hits


def behavioral_signal_score(candidate):
    signals = candidate.get("redrob_signals", {})

    profile = safe_number(signals.get("profile_completeness_score"), 50) / 100
    open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.35
    response = safe_number(signals.get("recruiter_response_rate"), 0)
    interview = safe_number(signals.get("interview_completion_rate"), 0)
    offer = safe_number(signals.get("offer_acceptance_rate"), 0)
    github = min(1.0, safe_number(signals.get("github_activity_score"), 0) / 100)
    saved = min(1.0, safe_number(signals.get("saved_by_recruiters_30d"), 0) / 12)
    views = min(1.0, safe_number(signals.get("profile_views_received_30d"), 0) / 80)

    verified = (
        (1.0 if signals.get("verified_email") else 0.0)
        + (1.0 if signals.get("verified_phone") else 0.0)
        + (1.0 if signals.get("linkedin_connected") else 0.0)
    ) / 3

    avg_response_hours = safe_number(signals.get("avg_response_time_hours"), 999)

    if avg_response_hours <= 24:
        response_speed = 1.0
    elif avg_response_hours <= 72:
        response_speed = 0.75
    elif avg_response_hours <= 168:
        response_speed = 0.45
    else:
        response_speed = 0.20

    notice_days = safe_number(signals.get("notice_period_days"), 90)

    if notice_days <= 30:
        notice_score = 1.0
    elif notice_days <= 60:
        notice_score = 0.75
    elif notice_days <= 90:
        notice_score = 0.45
    else:
        notice_score = 0.15

    score = (
        profile * 0.15
        + open_to_work * 0.10
        + response * 0.18
        + response_speed * 0.08
        + interview * 0.12
        + offer * 0.08
        + github * 0.10
        + saved * 0.07
        + views * 0.05
        + verified * 0.04
        + notice_score * 0.03
    )

    return clamp(score)


def education_score(candidate):
    text = " ".join(
        f"{edu.get('degree', '')} {edu.get('field_of_study', '')} {edu.get('tier', '')}"
        for edu in candidate.get("education", [])
    )

    text = clean_text(text)
    score = 0.0

    if any(
        field in text
        for field in ["computer science", "machine learning", "artificial intelligence", "data science"]
    ):
        score += 0.50

    if any(deg in text for deg in ["m.tech", "m.s", "master", "phd"]):
        score += 0.25
    elif any(deg in text for deg in ["b.tech", "b.e", "bsc", "b.sc", "bachelor"]):
        score += 0.15

    if "tier_1" in text:
        score += 0.25
    elif "tier_2" in text:
        score += 0.15

    return clamp(score)


def penalty_score(candidate_text, candidate):
    negative_score, negative_hits = score_keyword_hits(candidate_text, NEGATIVE_KEYWORDS)

    profile = candidate.get("profile", {})
    years = safe_number(profile.get("years_of_experience"), 0)
    signals = candidate.get("redrob_signals", {})

    penalty = negative_score * 0.18

    if years < 3:
        penalty += 0.12

    if safe_number(signals.get("notice_period_days"), 0) > 90:
        penalty += 0.07

    if signals.get("open_to_work_flag") is False:
        penalty += 0.04

    if safe_number(signals.get("recruiter_response_rate"), 0) < 0.10:
        penalty += 0.05

    return clamp(penalty, 0.0, 0.35), negative_hits


def make_reasoning(candidate, matched_skills, relevance_hits, negative_hits):
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    title = profile.get("current_title", "Candidate")
    years = safe_number(profile.get("years_of_experience"), 0)
    location = profile.get("location", "unknown location")
    response = safe_number(signals.get("recruiter_response_rate"), 0)
    notice = safe_number(signals.get("notice_period_days"), 0)
    open_to_work = signals.get("open_to_work_flag")

    skills = ", ".join(matched_skills[:4]) if matched_skills else "adjacent technical skills"
    evidence = ", ".join(relevance_hits[:3]) if relevance_hits else "JD-relevant background"

    concerns = []

    if notice > 90:
        concerns.append(f"{int(notice)} day notice")

    if response < 0.15:
        concerns.append("low recruiter response rate")

    if negative_hits:
        concerns.append("possible research/tutorial leaning")

    if not open_to_work:
        concerns.append("not explicitly open to work")

    concern_text = f" Concern: {'; '.join(concerns[:2])}." if concerns else ""

    return (
        f"{title} with {years:.1f} years in {location}; matches {skills} "
        f"and shows evidence of {evidence}. Signals include {response:.0%} recruiter response rate "
        f"and {int(notice)} day notice.{concern_text}"
    )


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    if not CANDIDATES_PATH.exists():
        raise FileNotFoundError(f"Missing file: {CANDIDATES_PATH}")

    if not JD_PATH.exists():
        raise FileNotFoundError(f"Missing file: {JD_PATH}")

    print("Reading official challenge files...")
    jd_text = read_docx(JD_PATH)

    print("First pass: fast scoring all candidates...")
    heap = []
    total_candidates = 0

    with open(CANDIDATES_PATH, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            total_candidates += 1
            candidate = json.loads(line)

            candidate_text = build_candidate_text(candidate)

            skill_score, matched_skills = skill_strength(candidate)
            prod_score, relevance_hits = production_relevance_score(candidate_text)
            seniority = seniority_score(candidate)
            signals = behavioral_signal_score(candidate)
            edu = education_score(candidate)
            penalty, negative_hits = penalty_score(candidate_text, candidate)

            fast_score = (
                skill_score * 0.32
                + prod_score * 0.25
                + seniority * 0.18
                + signals * 0.15
                + edu * 0.10
                - penalty
            )

            fast_score = clamp(fast_score)

            package = {
                "candidate": candidate,
                "candidate_text": candidate_text,
                "skill_score": skill_score,
                "matched_skills": matched_skills,
                "prod_score": prod_score,
                "relevance_hits": relevance_hits,
                "seniority": seniority,
                "signals": signals,
                "education": edu,
                "penalty": penalty,
                "negative_hits": negative_hits,
                "fast_score": fast_score,
            }

            item = (fast_score, candidate["candidate_id"], package)

            if len(heap) < SEMANTIC_POOL_SIZE:
                heapq.heappush(heap, item)
            else:
                heapq.heappushpop(heap, item)

    print(f"Loaded {total_candidates:,} candidates.")
    print(f"Selected top {len(heap):,} candidates for semantic re-ranking.")

    semantic_pool = [item[2] for item in heap]
    semantic_pool.sort(
        key=lambda row: (-row["fast_score"], row["candidate"]["candidate_id"])
    )

    print("Second pass: semantic JD-candidate re-ranking...")
    candidate_texts = [row["candidate_text"] for row in semantic_pool]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        max_df=0.95,
        dtype="float32",
    )

    tfidf = vectorizer.fit_transform([jd_text] + candidate_texts)
    semantic_scores = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()

    final_rows = []

    for idx, row in enumerate(semantic_pool):
        sem = float(semantic_scores[idx])

        final_score = (
            sem * 0.28
            + row["skill_score"] * 0.24
            + row["prod_score"] * 0.20
            + row["seniority"] * 0.13
            + row["signals"] * 0.10
            + row["education"] * 0.05
            - row["penalty"]
        )

        final_rows.append(
            {
                **row,
                "semantic_score": sem,
                "score_raw": clamp(final_score),
            }
        )

    final_rows.sort(
        key=lambda row: (
            -row["score_raw"],
            -row["signals"],
            -row["seniority"],
            row["candidate"]["candidate_id"],
        )
    )

    top_rows = final_rows[:TOP_N]

    best = top_rows[0]["score_raw"]
    worst = top_rows[-1]["score_raw"]
    spread = best - worst if best > worst else 1.0

    output = []

    for rank, row in enumerate(top_rows, start=1):
        normalized_score = 0.55 + 0.44 * ((row["score_raw"] - worst) / spread)

        output.append(
            {
                "candidate_id": row["candidate"]["candidate_id"],
                "rank": rank,
                "score": round(float(normalized_score), 6),
                "reasoning": make_reasoning(
                    row["candidate"],
                    row["matched_skills"],
                    row["relevance_hits"],
                    row["negative_hits"],
                ),
            }
        )

    output_df = pd.DataFrame(
        output,
        columns=["candidate_id", "rank", "score", "reasoning"],
    )

    output_df.to_csv(OUTPUT_PATH, index=False, quoting=csv.QUOTE_MINIMAL)

    print(f"\nSaved final submission file: {OUTPUT_PATH}")
    print("\nTop 10 candidates:")
    print(output_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
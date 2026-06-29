# TalentLens AI: Intelligent Candidate Ranking System

TalentLens AI is a robust Proof of Concept built for the INDIA RUNS Data & AI Challenge.
It ranks candidates for a complex Senior AI Engineer role by combining job description understanding, semantic relevance, technical skill matching, career metadata, and Redrob behavioral signals.

The system does not simply filter candidates by keywords. It uses a two-stage ranking pipeline to shortlist the most suitable candidates from a large candidate pool and produces a valid top-100 ranked submission.

## Problem Statement

Recruiters often need to evaluate thousands of candidates for one role. Traditional keyword-based filters may miss strong candidates because candidate profiles and job descriptions often use different wording.

TalentLens AI solves this by building an explainable candidate ranking system that considers:

* Job description relevance
* AI/ML skill alignment
* Retrieval, embeddings, and ranking system experience
* Seniority and years of experience
* Production and product-building signals
* Education relevance
* Redrob behavioral/activity signals
* Negative signals such as weak production evidence or research-only fit

## Project Objective

The objective is to identify the best-fit candidates for the given Senior AI Engineer job description and generate a ranked shortlist of the top 100 candidates in the required submission format.

Final output format:

```csv
candidate_id,rank,score,reasoning
```

## Dataset Used

The project uses the official challenge dataset files:

```text
data/
├── candidate.jsonl
├── job_description.docx
├── redrob_signals_doc.docx
├── candidate_schema.json
├── sample_submission.csv
├── submission_spec.docx
└── validate_submission.py
```

## Approach

TalentLens AI uses a two-pass ranking architecture.

### 1. Fast Candidate Screening

The first pass scans all candidates and calculates an initial relevance score using:

* Core AI skill strength
* Retrieval and ranking system relevance
* Production engineering indicators
* Seniority fit
* Education relevance
* Redrob behavioral signals
* Negative penalties

This step selects a smaller high-potential candidate pool for deeper scoring.

### 2. Semantic Re-ranking

The second pass applies TF-IDF vectorization and cosine similarity between the official job description and candidate profile text.

This helps the system understand contextual relevance beyond exact keyword matching.

### 3. Final Ranking

The final score combines:

* Semantic JD-candidate similarity
* AI skill strength
* Production and retrieval relevance
* Seniority fit
* Redrob behavioral/activity signals
* Education relevance
* Penalty adjustment

The top 100 candidates are selected and exported in the required submission format.

## Scoring Signals

TalentLens AI integrates multiple candidate signals:

### Technical Signals

* Python
* Machine Learning
* Deep Learning
* NLP
* LLMs
* Embeddings
* Vector Search
* RAG
* FAISS
* Pinecone
* Milvus
* Semantic Search
* Ranking Systems
* Re-ranking
* MLOps
* PyTorch
* TensorFlow

### Production and Product Signals

* Production deployment
* Shipped systems
* APIs and backend work
* Scalable systems
* Latency awareness
* Product ownership
* Startup or founding team experience

### Evaluation Signals

* NDCG
* MRR
* MAP
* Precision@K
* Recall@K
* A/B testing
* Offline evaluation
* Feedback loops

### Behavioral Signals

* Profile completeness
* Open-to-work status
* Recruiter response rate
* Interview completion rate
* Offer acceptance rate
* GitHub activity
* Recruiter saves
* Profile views
* Verification signals
* Notice period

## Ranking Formula

The final ranking uses a weighted scoring model:

```text
Final Score =
Semantic Similarity
+ AI Skill Strength
+ Production / Retrieval Relevance
+ Seniority Fit
+ Behavioral Signal Strength
+ Education Relevance
- Penalty Score
```

The final score is normalized before generating the submission file.

## Output

The system generates:

```text
outputs/talentlens_submission.csv
```

This file contains the top 100 candidates with:

* candidate_id
* rank
* score
* reasoning

The output was validated using the official validation script:

```bash
python data/validate_submission.py outputs/talentlens_submission.csv
```

## Project Structure

```text
TalentLens-AI-Candidate-Ranking-System/
│
├── data/
│   ├── candidate.jsonl
│   ├── job_description.docx
│   ├── redrob_signals_doc.docx
│   ├── candidate_schema.json
│   ├── sample_submission.csv
│   ├── submission_spec.docx
│   └── validate_submission.py
│
├── outputs/
│   └── talentlens_submission.csv
│
├── src/
│   └── ranker.py
│
├── presentation/
│
├── requirements.txt
└── README.md
```

## Tech Stack

* Python
* Pandas
* Scikit-learn
* TF-IDF Vectorization
* Cosine Similarity
* python-docx
* JSONL processing

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the ranking system:

```bash
python src/ranker.py
```

Validate the final submission:

```bash
python data/validate_submission.py outputs/talentlens_submission.csv
```

## Key Strengths

* Processes 100,000 candidates
* Uses official job description
* Uses official candidate schema
* Integrates Redrob behavioral signals
* Generates explainable candidate reasoning
* Uses semantic matching beyond keywords
* Produces a valid top-100 submission CSV
* Designed as a practical recruiter-facing POC

## Future Improvements

* Add transformer-based embeddings for deeper semantic understanding
* Add resume PDF parsing
* Build recruiter feedback loop for score calibration
* Add fairness and bias monitoring
* Add dashboard visualizations for recruiter review
* Deploy the system as a web app
* Integrate with ATS or HR platforms

## Project Status

Working Proof of Concept completed for the INDIA RUNS Data & AI Challenge.

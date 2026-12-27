# Autonomous Lead Enrichment Agent

An AI-powered lead enrichment system that visits publicly accessible company websites, extracts relevant business information, and produces structured company intelligence with source-backed evidence.

## Features

- **Automated website crawling:** Uses Playwright to visit company websites and discover relevant pages.
- **Content extraction:** Cleans and preprocesses webpage content before sending it to the LLM.
- **AI-powered company intelligence:** Extracts company names, overviews, target audiences, and leadership information.
- **Public contact discovery:** Collects publicly available contact email addresses.
- **Structured output:** Uses Pydantic models to validate extracted information.
- **Evidence verification:** Checks extracted claims against crawled page content and source URLs.
- **LinkedIn matching:** Associates leadership candidates with publicly discovered LinkedIn profile links when available.
- **Confidence scoring:** Calculates a heuristic score based on the presence of verified information categories.
- **Token usage tracking:** Tracks LLM token usage and supports estimated API cost reporting.

## Tech Stack

- Python
- Playwright
- BeautifulSoup
- Groq API
- Pydantic
- tiktoken
- python-dotenv

## Project Structure

```text
lead-enrichment-agent/
│
├── app/
│   ├── crawler.py
│   ├── llm.py
│   ├── schemas.py
│   ├── extractor.py
│   ├── preprocessor.py
│   └── browser_test.py
│
├── output/
│   └── output.json
│
├── requirements.txt
├── .gitignore
└── README.md
```

## How It Works

1. **Input:** The agent starts with a list of company domains.
2. **Crawling:** Playwright opens publicly accessible company pages and discovers relevant links.
3. **Preprocessing:** Extracted webpage content is cleaned and prepared for LLM processing.
4. **AI extraction:** The Groq-hosted LLM extracts company information into a structured format.
5. **Schema validation:** Pydantic validates the extracted response.
6. **Evidence verification:** The system checks whether extracted claims are supported by the crawled source content.
7. **Enrichment:** Public emails and available leadership LinkedIn links are added.
8. **Confidence scoring:** A heuristic score is calculated from the presence of verified information categories.
9. **Output:** Company intelligence is saved to `output/output.json`.

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/Akhil19156/lead-enrichment-agent.git
cd lead-enrichment-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Playwright Chromium

```bash
playwright install chromium
```

### 5. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Add any optional cost configuration variables supported by the application if you want estimated API cost reporting.

**Important:** Never commit your `.env` file or expose your API key.

## Run the Agent

From the project root, run:

```bash
python -m app.crawler
```

The agent processes the configured company domains and saves the results to:

```text
output/output.json
```

## Test Domains

The project has been tested with:

- https://www.postman.com/
- https://supabase.com/
- https://vapi.ai/

## Output

The generated JSON contains structured company intelligence, including:

- Company name
- Company overview
- Overview evidence and source URLs
- Target audience and supporting evidence
- Public contact emails and evidence
- Leadership names and roles
- LinkedIn profile URLs, when discovered
- Confidence score

## Evidence and Confidence Scoring

The system validates extracted information against the crawled webpage content rather than blindly accepting LLM-generated claims.

The confidence score is a **heuristic completeness indicator**, based on the presence of verified information categories such as company overview, target audience, contact emails, and leadership details.

It is not a statistical probability of correctness and does not guarantee that all available company information has been discovered.

## Limitations

- Only publicly accessible webpages are considered.
- Results depend on the content available on the crawled pages.
- Some websites may block automated browsing or restrict access.
- Leadership and LinkedIn information may be unavailable if the crawled pages do not contain suitable evidence.
- Extracted information may be incomplete when relevant details are not publicly published.
- LLM outputs are subject to validation and evidence-verification checks.

## Security

API credentials are stored in environment variables and excluded from version control using `.gitignore`.

## Author

**Akhil Kumar**  
B.Tech Computer Science and Engineering  
Ajay Kumar Garg Engineering College

[LinkedIn](https://linkedin.com/in/akhil-kumar-2271ba34b/) | [GitHub](https://github.com/Akhil19156)

import asyncio
import json
import os
import re

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import (
    urljoin,
    urlsplit,
    urlunsplit,
    unquote,
)

from dotenv import load_dotenv
from playwright.async_api import async_playwright

from .extractor import extract_clean_text
from .preprocessor import build_llm_context
from .llm import extract_company_intelligence

from .schemas import (
    CompanyIntelligence,
    LeadershipMember,
    ContactEmailEvidence,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

TARGET_DOMAINS = [
    "postman.com",
    "supabase.com",
    "vapi.ai",
]

MAX_PAGES_PER_COMPANY = 6

MAX_CONTEXT_TOKENS = 4000
RETRY_CONTEXT_TOKENS = 3000

OUTPUT_FILE = (
    Path(__file__).resolve().parent.parent
    / "output"
    / "output.json"
)

PAGE_PRIORITY = {
    "leadership": 16,
    "team": 16,
    "founder": 16,
    "about": 14,
    "company": 12,
    "contact": 10,
    "sales": 9,
    "press": 8,
    "support": 7,
    "careers": 5,
    "pricing": 4,
    "customer": 2,
    "story": 1,
}

LOW_PRIORITY_PATHS = [
    "/customers/",
    "/customer-stories",
    "/case-studies/",
]

IGNORED_EXTENSIONS = (
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".svg",
    ".zip",
    ".mp4",
    ".css",
    ".js",
)

EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)

SPECIAL_PURPOSE_EMAIL_TERMS = [
    "accommodation",
    "accommodations request",
    "disability or special need",
]


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def current_timestamp() -> str:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def normalize_domain(domain: str) -> str:
    """Convert company domain into homepage URL."""

    domain = domain.strip()

    if not domain.startswith(("http://", "https://")):
        domain = "https://" + domain

    parsed = urlsplit(domain)

    if not parsed.hostname:
        raise ValueError(f"Invalid domain: {domain}")

    return f"{parsed.scheme}://{parsed.netloc}"


def normalize_for_match(text: str) -> str:
    """Normalize text for evidence matching."""

    return re.sub(
        r"[^a-z0-9]+",
        "",
        text.casefold(),
    )


def canonical_page_url(url: str) -> tuple:
    """Normalize URLs for source-page comparison."""

    parsed = urlsplit(url)

    host = (parsed.hostname or "").lower()
    host = host.removeprefix("www.")

    return host, parsed.path.rstrip("/")


def is_token_limit_error(error: Exception) -> bool:
    """Identify Groq token-limit errors."""

    message = str(error).lower()

    indicators = [
        "413",
        "request too large",
        "tokens per minute",
        "rate_limit_exceeded",
        "tpm",
    ]

    return any(
        term in message
        for term in indicators
    )


def estimate_llm_cost(usage: dict) -> float | None:
    """
    Estimate API cost.

    Configure rates in .env as USD per million tokens.
    """

    input_rate = os.getenv(
        "GROQ_INPUT_USD_PER_1M_TOKENS"
    )

    output_rate = os.getenv(
        "GROQ_OUTPUT_USD_PER_1M_TOKENS"
    )

    if not input_rate or not output_rate:
        return None

    try:
        input_rate = float(input_rate)
        output_rate = float(output_rate)

        if input_rate < 0 or output_rate < 0:
            return None

        prompt_tokens = usage.get("prompt_tokens") or 0
        completion_tokens = usage.get("completion_tokens") or 0

        cost = (
            prompt_tokens * input_rate
            + completion_tokens * output_rate
        ) / 1_000_000

        return round(cost, 8)

    except (ValueError, TypeError):
        return None


# ============================================================
# 3. WEBSITE LINK DISCOVERY
# ============================================================

def discover_relevant_links(
    start_url: str,
    anchors: list,
) -> list:
    """Discover and rank relevant internal company links."""

    base_host = urlsplit(start_url).hostname.lower()
    base_host = base_host.removeprefix("www.")

    allowed_hosts = {
        base_host,
        f"www.{base_host}",
    }

    discovered = {}

    for anchor in anchors:

        href = anchor.get("href", "")
        text = anchor.get("text", "").lower()

        if not href:
            continue

        absolute_url = urljoin(start_url, href)
        parsed = urlsplit(absolute_url)

        if parsed.scheme not in ("http", "https"):
            continue

        if parsed.hostname not in allowed_hosts:
            continue

        path = parsed.path.lower()

        if path in ("", "/"):
            continue

        if path.endswith(IGNORED_EXTENSIONS):
            continue

        score = 0

        for term, weight in PAGE_PRIORITY.items():

            if term in path:
                score += weight

            elif term in text:
                score += max(1, weight // 3)

        for low_priority in LOW_PRIORITY_PATHS:

            if low_priority in path:
                score -= 10

        if score <= 0:
            continue

        clean_url = urlunsplit((
            parsed.scheme,
            parsed.netloc,
            parsed.path.rstrip("/") or "/",
            "",
            "",
        ))

        if clean_url not in discovered:

            discovered[clean_url] = {
                "url": clean_url,
                "score": score,
                "text": text,
            }

        else:

            discovered[clean_url]["score"] = max(
                discovered[clean_url]["score"],
                score,
            )

    return sorted(
        discovered.values(),
        key=lambda item: item["score"],
        reverse=True,
    )


# ============================================================
# 4. VISIT WEBSITE AND EXTRACT PUBLIC LINKS
# ============================================================

async def visit_page(page, url: str) -> dict:
    """
    Visit webpage and extract:
    - HTTP status
    - Title
    - Clean text
    - Public emails
    - LinkedIn links
    """

    try:

        response = await page.goto(
            url,
            wait_until="domcontentloaded",
            timeout=45000,
        )

        await page.locator("body").wait_for(
            state="visible",
            timeout=15000,
        )

        status = response.status if response else None
        title = await page.title()

        html = await page.content()
        content = extract_clean_text(html)

        anchors = await page.locator(
            "a[href]"
        ).evaluate_all(
            """
            elements => elements.map(element => {

                const parent =
                    element.closest("li") ||
                    element.parentElement;

                return {
                    href: element.href,

                    text: (
                        element.innerText ||
                        element.getAttribute("aria-label") ||
                        element.getAttribute("title") ||
                        ""
                    ).trim(),

                    context: (
                        parent?.innerText || ""
                    ).trim().slice(0, 300)
                };
            })
            """
        )

        public_links = []
        seen_links = set()

        for anchor in anchors:

            href = anchor.get("href", "")
            href_lower = href.lower()

            is_linkedin = "linkedin.com/" in href_lower
            is_email = href_lower.startswith("mailto:")

            if not (is_linkedin or is_email):
                continue

            if href in seen_links:
                continue

            seen_links.add(href)

            link = {
                "text": anchor.get("text", ""),
                "url": href,
                "context": anchor.get("context", ""),
            }

            public_links.append(link)

            content += (
                "\nPUBLIC LINK:\n"
                f"Text: {link['text']}\n"
                f"URL: {link['url']}\n"
                f"Context: {link['context']}\n"
            )

        if status and status >= 400:
            print(f"HTTP warning {status}: {url}")

        return {
            "url": page.url,
            "status": status,
            "title": title,
            "text": content,
            "public_links": public_links,
        }

    except Exception as error:

        print(f"Page failed: {url}")
        print("Reason:", str(error))

        return {
            "url": url,
            "status": None,
            "title": "",
            "text": "",
            "public_links": [],
            "error": str(error),
        }


# ============================================================
# 5. COMPANY CRAWLER
# ============================================================

async def crawl_company(
    domain: str,
    max_pages: int = MAX_PAGES_PER_COMPANY,
) -> list:
    """Crawl homepage and relevant internal pages."""

    if max_pages < 1:
        raise ValueError("max_pages must be at least 1")

    start_url = normalize_domain(domain)
    results = []

    async with async_playwright() as p:

        browser = await p.chromium.launch(
            headless=True,
        )

        try:

            page = await browser.new_page()

            print(f"\nOpening homepage: {start_url}")

            homepage = await visit_page(
                page,
                start_url,
            )

            results.append(homepage)

            if (
                homepage.get("error")
                or not homepage.get("status")
                or homepage["status"] >= 400
            ):
                return results

            anchors = await page.locator(
                "a[href]"
            ).evaluate_all(
                """
                elements => elements.map(element => ({
                    href: element.href,
                    text: (
                        element.innerText ||
                        element.getAttribute("aria-label") ||
                        element.getAttribute("title") ||
                        ""
                    ).trim()
                }))
                """
            )

            relevant_links = discover_relevant_links(
                start_url,
                anchors,
            )

            print(
                f"Found {len(relevant_links)} relevant links."
            )

            print("\nSelected pages:")

            selected_pages = relevant_links[:max_pages - 1]

            for item in selected_pages:
                print(
                    f"Score {item['score']}: {item['url']}"
                )

            for item in selected_pages:

                print(f"\nCrawling: {item['url']}")

                result = await visit_page(
                    page,
                    item["url"],
                )

                results.append(result)

        finally:
            await browser.close()

    return results


# ============================================================
# 6. DETERMINISTIC EMAIL EXTRACTION
# ============================================================

def collect_contact_email_evidence(
    pages: list,
) -> list[ContactEmailEvidence]:
    """Extract public emails using Python, not the LLM."""

    evidence_by_email = {}

    def add_email(
        email: str,
        page: dict,
        quote: str,
    ):
        """Validate and save an email with supporting context."""

        email = email.strip().lower()

        if not EMAIL_PATTERN.fullmatch(email):
            return

        quote_lower = quote.lower()

        if any(
            term in quote_lower
            for term in SPECIAL_PURPOSE_EMAIL_TERMS
        ):
            return

        if email not in evidence_by_email:

            evidence_by_email[email] = (
                page["url"],
                quote[:500],
            )

    for page in pages:

        page_text = page.get("text", "")

        # A. Extract mailto links.
        for link in page.get("public_links", []):

            href = link.get("url", "")

            if not href.lower().startswith("mailto:"):
                continue

            address = unquote(
                href[7:].split("?", 1)[0]
            )

            for email in EMAIL_PATTERN.findall(address):

                quote = (
                    link.get("context")
                    or link.get("text")
                    or ""
                ).strip()

                if email.casefold() not in quote.casefold():

                    quote = (
                        f"{quote}\nmailto:{email}"
                        if quote
                        else f"mailto:{email}"
                    )

                add_email(
                    email,
                    page,
                    quote,
                )

        # B. Extract emails visible in page text.
        lines = page_text.splitlines()

        for index, line in enumerate(lines):

            matches = EMAIL_PATTERN.findall(line)

            if not matches:
                continue

            start = max(0, index - 1)
            end = min(len(lines), index + 2)

            quote = "\n".join(
                lines[start:end]
            ).strip()

            for email in matches:

                add_email(
                    email,
                    page,
                    quote,
                )

    return [
        ContactEmailEvidence(
            email=email,
            source_url=source_url,
            quote=quote,
        )
        for email, (source_url, quote)
        in sorted(evidence_by_email.items())
    ]


# ============================================================
# 7. SOURCE EVIDENCE VALIDATION
# ============================================================

def find_source_page(
    source_url: str,
    pages: list,
):
    """Find the crawled page matching a source URL."""

    expected = canonical_page_url(source_url)

    for page in pages:

        if canonical_page_url(page["url"]) == expected:
            return page

    return None


def validate_quote(
    source_url: str,
    quote: str,
    pages: list,
) -> bool:
    """Verify that the quotation appears in its claimed source."""

    if not quote or len(quote.strip()) < 12:
        return False

    page = find_source_page(
        source_url,
        pages,
    )

    if not page:
        return False

    normalized_quote = normalize_for_match(quote)

    normalized_content = normalize_for_match(
        page.get("text", "")
    )

    return (
        bool(normalized_quote)
        and normalized_quote in normalized_content
    )


# ============================================================
# 8. TARGET AUDIENCE EVIDENCE VALIDATION
# ============================================================

AUDIENCE_STOP_WORDS = {
    "a",
    "an",
    "and",
    "at",
    "by",
    "for",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
    "team",
    "teams",
}


def normalize_audience_token(token: str) -> str:
    """Normalize simple plural forms for keyword comparison."""

    token = token.casefold()

    # Normalize common plural forms.
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"

    if token.endswith("sses") and len(token) > 5:
        return token[:-2]

    if (
        token.endswith("s")
        and not token.endswith("ss")
        and len(token) > 3
    ):
        return token[:-1]

    return token


def extract_audience_tokens(text: str) -> set[str]:
    """
    Extract meaningful audience keywords.

    Handles comma-separated numbers correctly.

    Example:
        "developers and 500,000 companies"

    Produces:
        {"developer", "500000", "company"}
    """

    raw_tokens = re.findall(
        r"\d[\d,]*|[a-z]+",
        text.casefold(),
    )

    tokens = set()

    for token in raw_tokens:

        # Remove commas from numeric values.
        token = token.replace(",", "")

        if token.isdigit():
            tokens.add(token)
            continue

        if token in AUDIENCE_STOP_WORDS:
            continue

        if len(token) <= 2:
            continue

        tokens.add(
            normalize_audience_token(token)
        )

    return tokens


def audience_quote_supports_audience(
    audience: str,
    quote: str,
) -> tuple[bool, list[str]]:
    """
    Check whether meaningful audience keywords appear
    in the supporting quotation.

    Returns:
        (is_supported, missing_keywords)
    """

    audience_tokens = extract_audience_tokens(
        audience
    )

    quote_tokens = extract_audience_tokens(
        quote
    )

    if not audience_tokens:
        return False, []

    missing_keywords = sorted(
        audience_tokens - quote_tokens
    )

    return (
        len(missing_keywords) == 0,
        missing_keywords,
    )


# ============================================================
# 9. LEADERSHIP NAME AND ROLE EVIDENCE VALIDATION
# ============================================================

def leadership_quote_supports_person(person) -> bool:
    """
    Require the evidence quotation to contain:
    - The person's complete name
    - The claimed professional role

    Merely mentioning a person's name is insufficient.
    """

    quote_tokens = set(
        re.findall(
            r"[a-z0-9]+",
            person.evidence_quote.lower(),
        )
    )

    name_tokens = set(
        re.findall(
            r"[a-z0-9]+",
            person.name.lower(),
        )
    )

    role_tokens = set(
        re.findall(
            r"[a-z0-9]+",
            person.role.lower(),
        )
    )

    ignored_role_words = {
        "and",
        "of",
        "the",
        "at",
        "for",
    }

    role_tokens -= ignored_role_words

    if not name_tokens or not role_tokens:
        return False

    return (
        name_tokens.issubset(quote_tokens)
        and role_tokens.issubset(quote_tokens)
    )


# ============================================================
# 10. LINKEDIN PROFILE MATCHING
# ============================================================

def find_linkedin_profile(
    person_name: str,
    pages: list,
) -> str | None:
    """
    Match a leadership member with an individual LinkedIn
    profile discovered on crawled company pages.

    Never generates or guesses profile URLs.
    """

    normalized_name = normalize_for_match(person_name)

    if not normalized_name:
        return None

    name_parts = [
        normalize_for_match(part)
        for part in person_name.split()
        if len(part) > 1
    ]

    candidates = []

    for page in pages:

        for link in page.get("public_links", []):

            profile_url = link.get("url", "")
            parsed = urlsplit(profile_url)

            hostname = (
                parsed.hostname or ""
            ).lower()

            path = parsed.path.lower()

            if not (
                hostname == "linkedin.com"
                or hostname.endswith(".linkedin.com")
            ):
                continue

            if "/in/" not in path:
                continue

            slug = path.split(
                "/in/",
                1,
            )[-1].strip("/")

            matching_text = " ".join([
                link.get("text", ""),
                link.get("context", ""),
                slug,
            ])

            normalized_matching_text = normalize_for_match(
                matching_text
            )

            full_match = (
                normalized_name in normalized_matching_text
            )

            parts_match = (
                len(name_parts) >= 2
                and all(
                    part in normalized_matching_text
                    for part in name_parts
                )
            )

            if full_match or parts_match:
                candidates.append(profile_url)

    unique_candidates = list(
        dict.fromkeys(candidates)
    )

    # Never select between ambiguous candidates.
    if len(unique_candidates) == 1:
        return unique_candidates[0]

    return None


# ============================================================
# 11. EVIDENCE-BASED CONFIDENCE SCORE
# ============================================================

def build_confidence_score(
    overview_evidence: list,
    audience_evidence: list,
    email_evidence: list,
    leadership: list,
    pages: list,
) -> float:
    """
    Calculate an evidence-coverage heuristic.

    This score indicates how many important information
    categories have supporting verified evidence.

    It is NOT a calibrated probability of factual accuracy.

    Weights:
        Overview evidence:       35%
        Audience evidence:       25%
        Email evidence:          20%
        Leadership evidence:     20%

    Missing leadership or email information does not mean
    the company has no leadership or contact emails. It means
    the crawler did not verify those details in the pages it
    visited.
    """

    score = 0.0

    # Company overview: 35%
    if overview_evidence:
        score += 0.35

    # Target audience: up to 25%
    if len(audience_evidence) >= 2:
        score += 0.25

    elif audience_evidence:
        score += 0.15

    # Verified public emails: 20%
    if email_evidence:
        score += 0.20

    # Verified leadership: 20%
    if leadership:
        score += 0.20

    return round(
        min(score, 0.95),
        2,
    )


# ============================================================
# 12. BUILD VERIFIED COMPANY INTELLIGENCE
# ============================================================

def build_verified_intelligence(
    extracted,
    pages: list,
) -> CompanyIntelligence:
    """
    Reconcile LLM extraction with crawled website evidence.

    Overview:
        Evidence quotation validation.

    Audience:
        Evidence quotation and keyword validation.

    Emails:
        Deterministic extraction using Python.

    Leadership:
        Source, full-name and role validation.

    LinkedIn:
        Matched using actual discovered profile links.
    """

    # --------------------------------------------------------
    # A. VERIFY COMPANY OVERVIEW
    # --------------------------------------------------------

    verified_overview_evidence = []

    for evidence in extracted.overview_evidence:

        if validate_quote(
            evidence.source_url,
            evidence.quote,
            pages,
        ):

            verified_overview_evidence.append(
                evidence
            )

        else:

            print(
                "Rejected unsupported overview evidence:",
                evidence.source_url,
            )

    if (
        extracted.company_overview.strip()
        and not verified_overview_evidence
    ):

        raise ValueError(
            "Company overview has no verified source evidence."
        )

    # --------------------------------------------------------
    # B. VERIFY TARGET AUDIENCE
    # --------------------------------------------------------

    verified_audience_evidence = []

    seen_audiences = set()

    for evidence in extracted.target_audience_evidence:

        source_page = find_source_page(
            evidence.source_url,
            pages,
        )

        if source_page is None:

            print(
                "Rejected audience:",
                evidence.audience,
                "| Reason: source page was not crawled.",
            )

            continue

        quote_valid = validate_quote(
            evidence.source_url,
            evidence.quote,
            pages,
        )

        if not quote_valid:

            print(
                "Rejected audience:",
                evidence.audience,
                "| Reason: quotation not found on source page.",
            )

            continue

        audience_valid, missing_keywords = (
            audience_quote_supports_audience(
                evidence.audience,
                evidence.quote,
            )
        )

        if not audience_valid:

            print(
                "Rejected audience:",
                evidence.audience,
                "| Unsupported keywords:",
                missing_keywords,
            )

            continue

        audience_key = evidence.audience.strip().casefold()

        if audience_key in seen_audiences:
            continue

        seen_audiences.add(audience_key)

        verified_audience_evidence.append(
            evidence
        )

    verified_audiences = [
        item.audience
        for item in verified_audience_evidence
    ]

    # --------------------------------------------------------
    # C. EXTRACT EMAILS DETERMINISTICALLY
    # --------------------------------------------------------

    email_evidence = collect_contact_email_evidence(
        pages
    )

    contact_emails = [
        item.email
        for item in email_evidence
    ]

    # --------------------------------------------------------
    # D. VERIFY LEADERSHIP
    # --------------------------------------------------------

    verified_leadership = []

    seen_leaders = set()

    for person in extracted.leadership:

        quote_valid = validate_quote(
            person.source_url,
            person.evidence_quote,
            pages,
        )

        identity_valid = leadership_quote_supports_person(
            person
        )

        if not quote_valid or not identity_valid:

            print(
                "Rejected unsupported leadership:",
                person.name,
                "| Role:",
                person.role,
            )

            continue

        person_key = normalize_for_match(
            person.name
        )

        if person_key in seen_leaders:
            continue

        seen_leaders.add(person_key)

        linkedin_url = find_linkedin_profile(
            person.name,
            pages,
        )

        verified_leadership.append(
            LeadershipMember(
                name=person.name,
                role=person.role,
                linkedin_url=linkedin_url,
                source_url=person.source_url,
                evidence_quote=person.evidence_quote,
            )
        )

    # --------------------------------------------------------
    # E. CALCULATE CONFIDENCE
    # --------------------------------------------------------

    confidence = build_confidence_score(
        overview_evidence=verified_overview_evidence,
        audience_evidence=verified_audience_evidence,
        email_evidence=email_evidence,
        leadership=verified_leadership,
        pages=pages,
    )

    # --------------------------------------------------------
    # F. BUILD FINAL PYDANTIC OBJECT
    # --------------------------------------------------------

    return CompanyIntelligence(
        company_name=extracted.company_name,

        company_overview=extracted.company_overview,

        overview_evidence=verified_overview_evidence,

        target_audience=verified_audiences,

        target_audience_evidence=verified_audience_evidence,

        contact_emails=contact_emails,

        contact_email_evidence=email_evidence,

        leadership=verified_leadership,

        confidence_score=confidence,
    )


# ============================================================
# 13. CONTENT PREPROCESSING
# ============================================================

def preprocess_company_pages(
    pages: list,
    max_tokens: int = MAX_CONTEXT_TOKENS,
):
    """Prepare clean website content for LLM extraction."""

    return build_llm_context(
        pages,
        max_tokens=max_tokens,
    )


# ============================================================
# 14. SAVE RESULTS TO JSON
# ============================================================

def save_results(results: list):
    """Save completed company results to output.json."""

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    successful = sum(
        1 for item in results
        if item["status"] == "success"
    )

    failed = len(results) - successful

    output_data = {
        "generated_at": current_timestamp(),

        "total_companies": len(results),

        "successful_companies": successful,

        "failed_companies": failed,

        "results": results,
    }

    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    temp_file.write_text(
        json.dumps(
            output_data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Atomic file replacement.
    temp_file.replace(OUTPUT_FILE)

    print(
        f"\nOutput saved to: {OUTPUT_FILE}"
    )


# ============================================================
# 15. PROCESS ONE COMPANY
# ============================================================

async def process_company(domain: str) -> dict:
    """Process one company independently."""

    print("\n" + "=" * 60)
    print(f"PROCESSING COMPANY: {domain}")
    print("=" * 60)

    result = {
        "domain": domain,

        "status": "failed",

        "processed_at": current_timestamp(),

        "crawl": {},

        "preprocessing": None,

        "intelligence": None,

        "confidence_method": (
            "Evidence-coverage heuristic; "
            "not a calibrated probability."
        ),

        "llm_usage": None,

        "estimated_cost_usd": None,

        "error": None,
    }

    try:

        # STEP 1: Crawl company website.
        pages = await crawl_company(domain)

        valid_pages = [
            page for page in pages
            if (
                page.get("text", "").strip()
                and (
                    page.get("status") is None
                    or 200 <= page["status"] < 400
                )
            )
        ]

        result["crawl"] = {
            "pages_crawled": len(pages),

            "pages_with_content": len(valid_pages),

            "page_failures": sum(
                1 for page in pages
                if (
                    page.get("error")
                    or (
                        page.get("status") is not None
                        and page["status"] >= 400
                    )
                )
            ),

            "pages": [
                {
                    "url": page.get("url"),

                    "status": page.get("status"),

                    "title": page.get("title"),

                    "public_links": page.get(
                        "public_links",
                        [],
                    ),

                    "error": page.get("error"),
                }
                for page in pages
            ],
        }

        if not valid_pages:

            raise RuntimeError(
                f"No usable website content found for {domain}"
            )

        # STEP 2: Token optimization.
        context, stats = preprocess_company_pages(
            valid_pages,
            max_tokens=MAX_CONTEXT_TOKENS,
        )

        if not context.strip():
            raise RuntimeError("Empty LLM context.")

        result["preprocessing"] = stats

        print("\nToken Statistics:")

        print(
            json.dumps(
                stats,
                indent=2,
            )
        )

        # STEP 3: LLM extraction.
        print("\nRunning LLM extraction...")

        try:

            extracted, usage = extract_company_intelligence(
                context
            )

        except Exception as error:

            if not is_token_limit_error(error):
                raise

            print("\nToken limit exceeded.")
            print("Retrying with smaller context...")

            context, stats = preprocess_company_pages(
                valid_pages,
                max_tokens=RETRY_CONTEXT_TOKENS,
            )

            result["preprocessing"] = stats

            extracted, usage = extract_company_intelligence(
                context
            )

            print("\nFallback extraction successful!")

        # STEP 4: Evidence verification.
        print("\nVerifying extracted information...")

        company_data = build_verified_intelligence(
            extracted,
            valid_pages,
        )

        # STEP 5: Store final intelligence.
        result["intelligence"] = company_data.model_dump(
            mode="json"
        )

        result["llm_usage"] = usage

        # STEP 6: Estimate API cost.
        result["estimated_cost_usd"] = estimate_llm_cost(
            usage
        )

        result["status"] = "success"

        print("\nVerified Company Intelligence:")

        print(
            company_data.model_dump_json(
                indent=2
            )
        )

        print("\nLLM Usage:")

        print(
            json.dumps(
                usage,
                indent=2,
            )
        )

    except Exception as error:

        result["error"] = str(error)

        print(
            f"\nCompany processing failed: {domain}"
        )

        print("Reason:", str(error))

    return result


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

async def main():

    print("\n" + "=" * 60)
    print("AUTONOMOUS LEAD ENRICHMENT AGENT")
    print("=" * 60)

    print("\nTarget companies:")

    for domain in TARGET_DOMAINS:
        print("-", domain)

    all_results = []

    # Process companies sequentially.
    for domain in TARGET_DOMAINS:

        company_result = await process_company(
            domain
        )

        all_results.append(
            company_result
        )

        # Save after each company.
        save_results(
            all_results
        )

    # FINAL EXECUTION SUMMARY
    print("\n" + "=" * 60)
    print("FINAL EXECUTION SUMMARY")
    print("=" * 60)

    for item in all_results:

        print(
            f"\n{item['domain']}: {item['status']}"
        )

        if item.get("error"):
            print(
                "Error:",
                item["error"],
            )

        if item.get("llm_usage"):

            print(
                "API tokens:",
                item["llm_usage"].get("total_tokens"),
            )

        if item.get("estimated_cost_usd") is not None:

            print(
                "Estimated cost (USD):",
                item["estimated_cost_usd"],
            )

        if item.get("intelligence"):

            print(
                "Verified emails:",
                len(
                    item["intelligence"]["contact_emails"]
                ),
            )

            print(
                "Verified leadership:",
                len(
                    item["intelligence"]["leadership"]
                ),
            )

            print(
                "Verified audiences:",
                len(
                    item["intelligence"]["target_audience"]
                ),
            )

            print(
                "Confidence score:",
                item["intelligence"]["confidence_score"],
            )

    successful = sum(
        1 for item in all_results
        if item["status"] == "success"
    )

    failed = len(all_results) - successful

    print("\nTotal Companies:", len(all_results))
    print("Successful:", successful)
    print("Failed:", failed)

    print("\nFinal output:", OUTPUT_FILE)
    print("\nExecution completed!")


# ============================================================
# 17. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    asyncio.run(main())

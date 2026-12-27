
import re
import tiktoken


# Approximate tokenizer for measuring and limiting context.
# Actual Groq model token counts may differ.
encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count approximate tokens in text."""

    return len(encoding.encode(text))


def remove_duplicate_lines(text: str) -> str:
    """Remove repeated lines while preserving their original order."""

    seen = set()
    unique_lines = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        # Normalize text for comparison
        normalized = re.sub(r"\s+", " ", line).lower()

        if normalized not in seen:
            seen.add(normalized)
            unique_lines.append(line)

    return "\n".join(unique_lines)


def build_llm_context(
    pages: list[dict],
    max_tokens: int = 7000
) -> tuple[str, dict]:
    """
    Combine crawled pages into a token-limited LLM context.
    Retain source URLs and page titles.
    """

    context_parts = []
    page_stats = []
    total_tokens = 0

    for page in pages:

        content = page.get("text", "").strip()

        if not content:
            continue

        # Remove duplicate lines
        content = remove_duplicate_lines(content)

        # Preserve source information
        page_content = (
            f"\nSOURCE URL: {page.get('url', '')}\n"
            f"PAGE TITLE: {page.get('title', '')}\n"
            f"CONTENT:\n{content}\n"
        )

        encoded = encoding.encode(page_content)

        remaining_tokens = max_tokens - total_tokens

        if remaining_tokens <= 0:
            break

        # Enforce token limit
        if len(encoded) > remaining_tokens:
            encoded = encoded[:remaining_tokens]
            page_content = encoding.decode(encoded)

        page_tokens = count_tokens(page_content)

        context_parts.append(page_content)
        total_tokens += page_tokens

        page_stats.append({
            "url": page.get("url", ""),
            "tokens": page_tokens
        })

        if total_tokens >= max_tokens:
            break

    final_context = "\n".join(context_parts)

    stats = {
        "tokenizer": "cl100k_base (approximate)",
        "max_tokens": max_tokens,
        "total_tokens": count_tokens(final_context),
        "pages_included": len(page_stats),
        "page_details": page_stats
    }

    return final_context, stats

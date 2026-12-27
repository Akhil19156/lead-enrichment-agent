
import re
from html import unescape

from bs4 import BeautifulSoup


def extract_clean_text(html: str, max_chars: int = 12000) -> str:
    """
    Convert webpage HTML into clean, readable text.

    Removes scripts, styles, navigation, footer,
    and other unnecessary elements.
    """

    soup = BeautifulSoup(html, "lxml")

    # Step 1: Remove unnecessary HTML elements
    unwanted_tags = [
        "script",
        "style",
        "svg",
        "nav",
        "footer",
        "header",
        "aside",
        "noscript",
        "iframe",
        "button",
        "form",
    ]

    for tag in soup.find_all(unwanted_tags):
        tag.decompose()

    # Step 2: Remove hidden elements
    for element in soup.find_all(attrs={"aria-hidden": "true"}):
        element.decompose()

    for element in soup.find_all(attrs={"hidden": True}):
        element.decompose()

    # Step 3: Remove common cookie banners and popups
    noise_keywords = [
        "cookie",
        "consent",
        "popup",
        "modal",
        "chat-widget",
    ]

    for element in soup.find_all(["div", "section"]):
        element_id = element.get("id", "")

        classes = element.get("class", [])

        identifier = (
            element_id + " " + " ".join(classes)
        ).lower()

        if any(word in identifier for word in noise_keywords):
            element.decompose()

    # Step 4: Prefer main content over the complete body
    content_root = (
        soup.find("main")
        or soup.find(attrs={"role": "main"})
        or soup.find("article")
        or soup.body
        or soup
    )

    # Step 5: Extract readable text
    raw_text = content_root.get_text(separator="\n")

    # Step 6: Normalize whitespace
    raw_lines = raw_text.splitlines()

    clean_lines = []

    for line in raw_lines:

        line = unescape(line)

        line = re.sub(r"\s+", " ", line).strip()

        if not line:
            continue

        # Avoid consecutive duplicate lines
        if clean_lines and clean_lines[-1] == line:
            continue

        clean_lines.append(line)

    # Step 7: Join text
    clean_text = "\n".join(clean_lines)

    # Step 8: Limit the amount of content
    return clean_text[:max_chars]

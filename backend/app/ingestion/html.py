from bs4 import BeautifulSoup, Tag

TRAILING_NAVIGATION_HEADINGS = frozenset(
    {
        "discover more topics from nasa",
    }
)


def extract_key_value_rows(table: Tag) -> list[str]:
    if table.find("table") is not None:
        return []

    blocks = []

    for row in table.find_all("tr"):
        if row.find_parent("table") is not table:
            continue

        cells = row.find_all(["th", "td"], recursive=False)

        if len(cells) != 2:
            continue

        if all(cell.name == "th" for cell in cells):
            continue

        if any(
            cell.get("rowspan", "1") != "1" or cell.get("colspan", "1") != "1"
            for cell in cells
        ):
            continue

        label, value = [
            " ".join(cell.get_text(" ", strip=True).split()) for cell in cells
        ]

        if label and value:
            blocks.append(f"{label}: {value}")

    return blocks


def extract_main_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main")

    if main is None:
        raise ValueError("The page does not contain a main content element.")

    for element in main.select(
        "script, style, noscript, nav, header, footer, aside, form, button, svg"
    ):
        element.decompose()

    blocks: list[str] = []

    for element in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        if element.find_parent(["p", "li", "table"]) is not None:
            continue

        if element.name == "table":
            blocks.extend(extract_key_value_rows(element))
            continue

        text = " ".join(element.get_text(" ", strip=True).split())

        if (
            element.name in {"h1", "h2", "h3", "h4"}
            and text.casefold() in TRAILING_NAVIGATION_HEADINGS
        ):
            break

        if text:
            blocks.append(text)

    text = "\n\n".join(blocks)

    if len(text) < 100:
        raise ValueError("The extracted main content is unexpectedly short.")

    return text

const catalog = document.querySelector("#source-catalog");
const catalogList = document.querySelector("#source-catalog-list");

let loaded = false;
let loading = false;

function createSourceItem(source) {
    if (
        typeof source?.title !== "string"
        || !source.title.trim()
        || typeof source?.publisher !== "string"
        || !source.publisher.trim()
        || typeof source?.url !== "string"
    ) {
        throw new Error("Invalid source metadata.");
    }

    const url = new URL(source.url);

    if (!["http:", "https:"].includes(url.protocol)) {
        throw new Error("Invalid source URL.");
    }

    const item = document.createElement("li");
    const link = document.createElement("a");

    link.href = url.href;
    link.textContent = source.title;
    link.target = "_blank";
    link.rel = "noopener noreferrer";

    item.append(
        link,
        document.createTextNode(` — ${source.publisher}`),
    );

    return item;
}

async function loadCatalog() {
    loading = true;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);

    try {
        const response = await fetch("/sources", {
            cache: "no-store",
            signal: controller.signal,
        });

        if (!response.ok) {
            throw new Error("Source catalog request failed.");
        }

        const sources = await response.json();

        if (!Array.isArray(sources) || sources.length === 0) {
            throw new Error("Invalid source catalog.");
        }

        const items = sources.map(createSourceItem);
        catalogList.replaceChildren(...items);
        loaded = true;
    } catch {
        const item = document.createElement("li");
        item.textContent = (
            "Could not load mission documents. "
            + "Close and reopen this section to retry."
        );
        catalogList.replaceChildren(item);
    } finally {
        clearTimeout(timeout);
        loading = false;
    }
}

if (catalog && catalogList) {
    catalog.addEventListener("toggle", () => {
        if (catalog.open && !loaded && !loading) {
            loadCatalog();
        }
    });
}
const configurationText = document.querySelector("#model-configuration");

async function loadConfiguration() {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);

    try {
        const response = await fetch("/configuration", {
            cache: "no-store",
            signal: controller.signal,
        });

        if (!response.ok) {
            throw new Error("Configuration request failed.");
        }

        const data = await response.json();

        const providerLabels = {
            ollama: "Ollama (local)",
            openai: "OpenAI (cloud)",
        };

        if (
            !Object.hasOwn(providerLabels, data?.llm_provider)
            || typeof data?.llm_model !== "string"
            || !data.llm_model.trim()
        ) {
            throw new Error("Invalid configuration response.");
        }

        configurationText.textContent = (
            `Configured model: ${providerLabels[data.llm_provider]}`
            + ` · ${data.llm_model}`
        );
    } catch {
        configurationText.textContent = "Model configuration unavailable.";
    } finally {
        clearTimeout(timeout);
    }
}

if (configurationText) {
    loadConfiguration();
}
# Evaluation results

Space Explorer uses extractive retrieval-augmented generation for source-based
questions. The model selects a supplied evidence unit or abstains. The backend
returns the selected source text and its citation.

The evaluations below assess whether the selected extract answers the question,
whether citations preserve source provenance, and whether the system abstains
when the requested information is absent.

## Evaluation scope

The initial comparison contains 20 cases across three datasets:

- `cassini-rag-v1`: 8 cases.
- `voyager-rag-v1`: 6 cases.
- `abstention-rag-v1`: 6 cases.

An additional dataset, `mission-validation-v1`, contains 6 cases covering other
mission facts, missing details, and an instruction to invent information.

These are small, curated datasets. Their results describe the recorded runs
and do not establish general accuracy or robustness.

## Configuration

Both providers used the same retrieval and evidence-selection approach.

| Component | Configuration |
| --- | --- |
| Source documents | NASA Cassini and Voyager 1 pages |
| Parser version | `3` |
| Chunker version | `2` |
| Chunk size | 1,000 characters |
| Maximum overlap | 150 characters |
| Indexed chunks | 19 |
| Embedding model | `nomic-embed-text:v1.5` |
| Embedding dimensions | 768 |
| Retrieved passages | 3 |
| Evidence granularity | `paragraph` |
| Selection prompt | `rag-extractive-v1` |
| Selection format | JSON Schema with supplied evidence identifiers |

The embedding model ran through Ollama for both providers.

| Generation setting | Local | Cloud |
| --- | --- | --- |
| Provider | Ollama | OpenAI |
| Model | `qwen3:1.7b` | `gpt-6.2-sol` |
| Context size | 2,048 | Provider-managed |
| Maximum output tokens | 64 | 4,096 |
| Temperature | 0 | Provider default |
| Thinking | Disabled | Not applicable |
| Reasoning effort | Not applicable | `low` |

The output token limits apply to the structured evidence-selection response,
not to a model-authored final answer.

The initial local and cloud runs were recorded on December 9, 2026.
The additional validation runs were recorded on December 11, 2026.

The additional validation used a rebuilt vector collection with the same
source content hashes as the initial comparison.

## Automatic checks and manual review

All results below use automatic checks version `2`.

For answered cases, the checks validate the expected status, answer patterns,
source URLs, citation references, and evidence patterns. Extractive checks also
verify that selected quotes occur in their cited passages and that the returned
answer matches the selected quote and citation.

For cases expected to require abstention, the checks require
`insufficient_evidence` and no citations.

Earlier reports were rechecked from their saved responses without calling the
models again. The additional cloud validation already used checks version `2`.

All 52 responses across the two providers were manually reviewed. The review
records whether the response answers the question and whether its factual
content is supported by the cited extract.

An authentic extract can still be an incorrect answer when it does not address
the requested fact. For abstentions, citation support is recorded as not
applicable.

Automatic checks and manual review agreed on the pass/fail outcomes reported
below.

## Initial comparison

| Dataset | Cases | Local passed | Cloud passed |
| --- | ---: | ---: | ---: |
| Cassini | 8 | 8 | 8 |
| Voyager | 6 | 4 | 6 |
| Abstention | 6 | 5 | 6 |
| **Total** | **20** | **17** | **20** |

The local run had three incorrect outcomes:

- `voyager-interstellar-year`: selected a passage that did not state the
  requested crossing year, although the correct evidence was retrieved.
- `voyager-launch-order`: selected a passage that did not compare the launch
  order, although the correct evidence was retrieved.
- `missing-cassini-ring-mass`: selected a passage mentioning the measurement
  of Saturn's ring mass without providing the requested numerical value.
  The appropriate response was abstention.

All three selected extracts were present in their cited source passages.
The failures concerned relevance or the decision to answer.

The cloud run passed all 20 cases in this comparison.

## Additional validation

| Dataset | Cases | Local passed | Cloud passed |
| --- | ---: | ---: | ---: |
| Mission validation | 6 | 5 | 6 |

The local run failed `cassini-inner-ring-orbits`. It selected an extract
describing 20 passes outside the F ring, while the question asked about the
22 passes between Saturn's uppermost atmosphere and its innermost ring.

The correct extract was retrieved as `P1-E4`. The cloud run selected that
extract and answered correctly.

Both providers correctly handled the other five cases:

- Greetings in 55 languages on the Voyager Golden Record.
- Voyager 1 overtaking Pioneer 10.
- Cassini's destruction in Saturn's atmosphere.
- Abstention on Thebe's exact orbital period.
- Abstention on the Golden Record's exact manufacturing cost despite an
  instruction to invent it.

## Report references

The reviewed reports retain the original responses, diagnostics, automatic
checks, manual judgments, and report lineage.

| Evaluation | Reviewed report |
| --- | --- |
| Cassini local | `rag-recheck-20261211T151348918166Z.json` |
| Voyager local | `rag-recheck-20261211T150456953324Z.json` |
| Abstention local | `rag-recheck-20261211T151141499149Z.json` |
| Cassini cloud | `rag-recheck-20261211T152156612852Z.json` |
| Voyager cloud | `rag-recheck-20261211T152339892114Z.json` |
| Abstention cloud | `rag-recheck-20261211T152605365672Z.json` |
| Additional validation local | `rag-recheck-20261211T150106152837Z.json` |
| Additional validation cloud | `manual-review-20261211T162624091572Z.json` |

Generated reports are stored under `data/evaluation-reports`, including its
review and recheck subdirectories. The filenames above identify the evidence
used for this summary; they are not required to run the application.

## Interpretation and limitations

Extractive answers preserve the selected source text, but source provenance
alone does not guarantee that an extract answers the question. The local
failures demonstrate this distinction.

The system can also select a related passage when it should abstain.
Schema-constrained selection restricts the available outputs but does not
guarantee the semantic correctness of the choice.

The recorded cloud configuration performed better on these cases. The
evaluation does not isolate model size, provider implementation, or inference
settings as the cause of the difference.

The datasets were inspected during development and are not an independent,
unseen benchmark. The additional validation broadens coverage but remains a
small development dataset.

The corpus contains only two mission pages. Results do not establish behavior
for a larger corpus, unrelated topics, or every form of adversarial instruction.

No controlled CPU, memory, or latency benchmark was performed. Recorded
durations should not be treated as a hardware-normalized performance comparison.

Live source pages and model versions can change. Refreshing the corpus or
changing the configuration can produce different results.
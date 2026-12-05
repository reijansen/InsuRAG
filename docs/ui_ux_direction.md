# InsuRAG UI/UX Direction

## Purpose

InsuRAG is an evidence-first information assistant for people asking questions about the materials in the project's frozen corpus. The interface should help users understand an answer, inspect its supporting source passages, and see where the available documents leave uncertainty.

The first version is a single-page Streamlit application. Its main experience is question answering; users may optionally add temporary context for a question or explicitly request product exploration. The system may surface products whose documented features or stated rules appear relevant, but it does not tell users what to buy or establish suitability, approval, coverage, or eligibility.

## Audience and success

The primary audience is a person exploring insurance information who may not know the terminology or the limits of a product primer. The screen should make it easy to:

1. Ask a question in everyday language.
2. Read a concise answer and understand its qualifications.
3. Open the exact source passage supporting a material claim.
4. Add only relevant, non-sensitive context for the current chat when it would help.
5. Recognize when evidence is missing, conditional, conflicting, incomplete, or potentially outdated.

The prototype succeeds when users can trace claims to the current corpus and distinguish documented facts from unresolved questions. It does not measure success by the number of products shown or by conversion to a purchase.

## Experience model

### Primary flow

1. The user starts on a question-first screen and enters a question or selects an example prompt.
2. The user can optionally open **Add context** to state what they want clarified or compared. Context applies only to the current chat. It does not create a saved profile.
3. The app retrieves evidence and presents a short answer, qualifications, and source references.
4. The user opens a citation to inspect the matching passage and source location.
5. The user can ask a follow-up, clear the current session, or explicitly request product exploration.

Do not automatically turn every factual question into product discovery. Offer product exploration only when the user explicitly asks to explore options using context they provided in the current chat.

### Initial screen

- Use one clear page title and a brief statement that answers are based on the collected project documents.
- Place the question input at the top of the working area.
- Show three example prompts covering product details, an insurance term, and context-based product exploration. Phrase them as questions, without implying that the corpus can answer every possible question.
- Keep **Add context** collapsed until the user opens it. Explain that it accepts optional, non-sensitive details about what the user wants to compare or clarify.
- Keep chat messages and context in the active Streamlit session only. Provide a **New chat** action that clears both.
- Keep the corpus scope and source-date information accessible in a compact help or scope area.

### Answer screen

Present results in this order:

1. **Answer:** a direct, plain-language response.
2. **Conditions and limits:** qualifications, exceptions, unresolved underwriting details, source conflicts, and time sensitivity that materially affect the answer.
3. **Sources:** citations beside the claims they support, with an option to inspect each passage.
4. **Next step, when useful:** a neutral suggestion to check the current authoritative source or ask a qualified representative when the corpus cannot settle the question.

For context-based exploration, show each surfaced product as an unranked option. Each option should include:

- **Why it surfaced:** the user-provided fact and the documented feature or explicit rule that relate.
- **What the source says:** supporting facts and citations.
- **What remains unknown:** missing terms or conditions that prevent a definitive conclusion.

Avoid overall scores, “best match” rankings, purchase calls to action, and language that turns an apparent match into confirmed eligibility or suitability.

## Layout and signature interaction

Use a standard, single-page Streamlit layout. On a wide screen, give the answer the larger column and use the adjacent column for inspected evidence. On a narrow screen, stack the evidence directly after the answer or claim it supports. Keep form controls and conversation navigation in familiar locations.

The signature interaction is an **evidence chain**: every material claim has a source marker, and selecting the marker opens and highlights the exact retrieved passage. The source panel should show the source title, page/section or FAQ locator, and the relevant passage. The panel must not create citation text independently of chunk metadata.

Use the shared chunk and citation fields defined in [the ingestion documentation](../src/insurag/ingestion/README.md). The interface should receive the validated source references from the answer pipeline and display them consistently.

## Temporary context and privacy behavior

- Treat **Add context** as optional chat-specific information, not a profile setup flow.
- Explain that context can describe what the user wants to compare or clarify. Ask only for details relevant to that request.
- Let users leave context blank or mark a detail unknown; do not infer missing values.
- Keep messages and context in Streamlit session state for the active session only. **New chat** clears both; ending the session discards them.
- Do not persist conversations or context to files, logs, or a database, and do not share one session's data with another session.
- Advise users not to enter names, contact details, policy numbers, or detailed health information.
- Use fictional personas for stored demonstrations and evaluation.

## Visual direction

### Direction statement

Use the clarity of an annotated public reference guide: readable, calm, and precise. The interface should feel designed for careful reading and source checking, with the evidence itself as the most distinctive visual element.

### Hierarchy, color, and type

- Use a light reading surface and dark, high-contrast text for sustained reading.
- Use a restrained blue for interactive evidence links, selected citations, and active navigation in both appearance modes.
- Use amber for conditions or unresolved details. Reserve red for actual errors, not for ordinary uncertainty.
- Use a clear sans-serif body face with a deliberate heading scale. Give answer, qualification, source title, and passage text visibly different roles.
- Use spacing and thin dividers to separate answer, conditions, and evidence. Keep decoration subordinate to source content.
- Ensure meaning does not depend on color alone; pair every status color with a text label or icon whose meaning is clear.
- Display the supplied InsuRAG logo in the sidebar using the transparent asset at `app/assets/insurag_logo.png`. Keep surrounding branding restrained so the logo does not compete with the question and evidence.
- Use the shield mark at `app/assets/insurag_favicon.png` as the browser-tab icon.

Use motion only for useful feedback such as opening a citation panel or revealing a response. Keep transitions short and respect reduced-motion preferences if custom animation is added.

## States and interface copy

Design the full response lifecycle, not only a successful answer.

| State | Behavior and copy direction |
|---|---|
| Initial / no question | Keep the prompt examples visible and make the next action clear. |
| Retrieving / generating | Show that the app is finding source passages and preparing an answer. Avoid simulated progress percentages. |
| Answer with evidence | Show the answer and its source markers; let users expand passages. |
| No supporting evidence | Say the current materials do not establish the requested detail. Do not fill the gap from model knowledge. |
| Conflicting or incomplete evidence | Identify the conflict or missing detail and cite the relevant passages. Use “unknown or conditional” where appropriate. |
| Context-based exploration | Explain the documented rule match or conflict and what remains unresolved. Do not imply approval or suitability. |
| Primary provider fallback | If the primary model is unavailable and the backup is being tried, show a brief status when it affects waiting. If the backup answers, include a quiet “Backup model used” note in response details. |
| All providers unavailable | Preserve the question and show a clear temporary-unavailable message with a retry action. Do not display a partial or fabricated answer. |
| Input or application error | Explain the action the user can take. Keep technical details in logs rather than exposing stack traces. |

## Responsive and accessibility requirements

- Keep the main question, answer, evidence, and clear-session action usable on narrow screens without horizontal scrolling.
- Use semantic headings in order and descriptive labels for all inputs and controls.
- Ensure keyboard users can reach and operate prompt examples, optional context, source controls, and retry actions.
- Provide visible focus states and adequate spacing for touch controls.
- Meet WCAG AA contrast for text and controls; do not use color as the sole signal for result status.
- Keep source text selectable and readable at browser zoom.

## Technical boundaries

- Streamlit is the interface framework for the prototype.
- Keep conversation state and optional chat context in Streamlit session state; do not add accounts or persisted conversations in the first version. Clear both when the user starts a new chat.
- Render citations from validated chunk/source metadata. Never accept model-written URLs, page numbers, or source names as authoritative without checking them against retrieved records.
- Model-provider failover is handled by the generation layer. Keep its user-facing status consistent with the provider design in [next steps](next_steps.md).
- The app answers from the frozen project corpus. It should not perform live web search or imply that the corpus contains complete contracts or current internal records.

## Streamlit development checklist

Work through these phases in order. The UI can be built in parallel with ingestion, retrieval, screening, and generation as long as the agreed chunk and citation fields remain the shared interface. Check an item only after the behavior is present in the app and reviewed.

### Phase 1: App skeleton

- [x] Create the Streamlit entry point under `app/`.
- [x] Add a small navigation choice with the question flow as the primary view.
- [x] Show the project scope and limitations.
- [x] Add example questions for a product detail, an insurance term, and context-based exploration.
- [x] Add optional, non-sensitive chat context without creating a saved profile.
- [x] Show a clearly labeled placeholder instead of a fabricated answer or citation.
- [x] Keep conversation messages and context in the current session and clear them with **New chat**.
- [x] Document the launch command in `app/README.md` and configure the light/dark themes and Poppins font.
- [x] Launch the app in the target environment and confirm the screen renders without errors.

### Phase 2: Core question flow

- [x] Show an initial empty state with example prompts and a labeled question input.
- [x] Route typed questions and example prompts through the same submission flow; ignore blank or whitespace-only submissions.
- [x] Display multiple user questions and clearly labeled, ungenerated placeholder responses in chronological order.
- [x] Preserve the current conversation during Streamlit reruns and clear it with **New chat**.
- [ ] Add a real loading state when retrieval or generation is connected; do not simulate progress.
- [ ] Preserve the user's question and show a recoverable error if retrieval or generation fails.

### Phase 3: Retrieval baseline

- [ ] Confirm the chunk and citation fields with ingestion before wiring retrieval.
- [ ] Connect the app to Jansen's retrieval baseline, starting with sample chunks if Julia's corpus index is not ready.
- [ ] Show retrieved passages with source title and page, section, or FAQ locator.
- [ ] Let users inspect the evidence used for a response.
- [ ] Display a no-evidence state when retrieval returns no useful passages.

### Phase 4: Context-based product exploration

- [ ] Use optional context only for an explicitly requested exploration flow.
- [ ] Let users leave context blank or mark details unknown; do not infer missing details.
- [ ] Show documented product options without ranking them or calling them recommendations.
- [ ] Explain why each option surfaced, cite its evidence, and identify unresolved conditions.
- [ ] Keep context in session state only and clear it with **New chat** or session termination.

### Phase 5: Grounded answer presentation

- [ ] Connect Junel's grounded answer generation interface.
- [ ] Place citations beside material claims and open the exact retrieved passage from validated metadata.
- [ ] Distinguish documented facts, conditions, missing details, and conflicting evidence.
- [ ] Abstain when the corpus does not support an answer; do not fill gaps with model knowledge.
- [ ] Present provider fallback or all-providers-unavailable states without exposing technical traces.

### Phase 6: Integration

- [ ] Connect ingestion, retrieval, context screening, generation, and the Streamlit interface through agreed interfaces.
- [ ] Confirm citation source locations survive the complete request flow.
- [ ] Review representative factual, unsupported, conditional, and context-based exploration questions.
- [ ] Confirm errors and empty results do not produce unsupported answers or product claims.

### Phase 7: Demo polish and review

- [ ] Check keyboard navigation, labels, focus visibility, contrast, and narrow-screen layout.
- [ ] Review empty, loading, error, no-evidence, citation, and clear-session states.
- [ ] Have all three developers review the end-to-end demo against this document and the corpus scope.
- [ ] Record remaining limitations before presenting or deploying the demo.

Defer accounts, saved chat history, database persistence, elaborate dashboards, custom animations, and purchase-oriented flows until a demonstrated project need changes the scope.

## Review checklist

Before presenting the demo, review it with representative questions and fictional personas:

- Can a user tell how to ask a direct factual question and how to request context-based exploration?
- Does every material claim open to a passage that supports it?
- Are unknown, conditional, conflicting, and unsupported answers visibly distinct?
- Are surfaced product options unranked and explained with evidence and gaps?
- Can the user leave context blank and clear messages and context with **New chat**?
- Do loading, provider fallback, all-provider failure, and no-evidence states preserve the user's question and avoid fabricating an answer?
- Does the layout remain usable by keyboard and on a narrow screen?

## Ownership

- **Jansen:** Streamlit layout, question and context flow, response/evidence presentation, responsive states, and provider-fallback status.
- **Junel:** grounded response structure, citation validation, context-screening labels, and answer-state behavior.
- **Julia:** chunk/source locations used by citation display and evaluation of evidence traceability.
- **All three:** review accessibility, factual behavior, uncertainty, and the full interaction against the agreed scope.

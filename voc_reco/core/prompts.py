"""All LLM prompts in one place. Domain wording comes from config `domain`."""
from voc_reco.config import CFG


def domain():
    d = CFG["domain"]
    return f"{d['name']}. {' '.join(d['description'].split())}"


MEANING = {
    "cause": ("the ROOT CAUSE: why the problem happened (e.g. 'Zigbee device lost its pairing after a hub "
              "firmware update', 'washer door lock sensor fault'), not the customer's symptom "
              "(e.g. 'device shows offline', 'washer won't start')"),
    "resolution": ("the ACTION the support team took to fix the problem (e.g. 'guided the customer to "
                   "remove and re-pair the device', 'booked a service engineer visit')"),
}
PATTERN = {"cause": "CAUSE_<AREA>_<SPECIFIC>", "resolution": "RES_<ACTION>_<OBJECT>"}


def areas(field):
    key = "cause_areas" if field == "cause" else "resolution_actions"
    return ", ".join(CFG["domain"].get(key, []))


NAME = """You are building a {field} taxonomy for customer Voice-of-Customer (VoC) data.
Product domain: {domain}

These {field} descriptions, written by support engineers, were grouped together automatically
(frequency in brackets):
{texts}

Propose ONE taxonomy entry for this group. A {field} code describes {meaning}.
Suggested {area_word}: {areas}. Use another one only if none fits.
The VoC covers many kinds of devices. If the group is about one kind of device (e.g. washer, TV,
sensor, phone), put that device in the code and name; if it applies to any device, keep it general.
Return a JSON object with keys:
  "code": pattern {pattern}; uppercase letters, digits and underscores; max 40 characters
  "name": short human-readable name
  "definition": one sentence
  "include": what belongs here
  "exclude": similar-looking cases that do NOT belong here
  "is_coherent": true if all texts mean the same thing, else false
  "note": if not coherent, how the group should be split; otherwise empty"""

CATEGORIES = """Below is a {field} taxonomy for {domain_name} VoC data (CODE: name).

{entries}

Group the codes into 8 to 15 categories. Every code must appear in exactly one category.
Category names are short UPPER_SNAKE_CASE words such as CONNECTIVITY or AUTOMATION.
Return JSON: {{"categories": [{{"category": "...", "codes": ["..."]}}]}}"""

SAME_PAIR = """Two codes from a {field} taxonomy for {domain_name} VoC data:
A) {a}
B) {b}
Do they describe the same {thing}, so that support engineers would use them interchangeably?
Return JSON: {{"same": true or false, "reason": "one sentence"}}"""

LABEL = """Product domain: {domain}

{title} taxonomy (CODE: definition | NOT: exclusions):
{tax}

Assign each numbered {field} text below to exactly one code from the taxonomy.{multi}
Use {unknown} if the text is too vague to tell (e.g. "NA", "checked", "issue resolved"),
and {other} if it is clear but fits no code. Give a confidence from 0 to 1.

Texts:
{texts}

Return JSON: {{"items": [{{"i": <number>, "code": "...", {second}"confidence": 0.0}}]}}"""

CRITIC = """You are reviewing a {field} taxonomy for {domain_name} VoC data before it goes live.

{tax}

List (1) pairs of codes whose definitions overlap so much that a labeler could not tell them
apart, and (2) codes whose definitions are too vague to apply consistently.
Return JSON: {{"overlaps": [{{"a": "...", "b": "...", "why": "..."}}],
               "vague": [{{"code": "...", "why": "..."}}]}}"""

SUMMARY = """Product domain: {domain}

Rewrite each customer message as a neutral English summary for search.
Format: "Issue: <what is wrong>. Device/feature: <device type, protocol, app area or integration>.
Trigger: <when it happens, e.g. after an update, during pairing>. Impact: <effect on the customer>."
Rules: at most 45 words; leave out a part that is not mentioned; do not guess the cause;
no names, IDs or emotions; keep model names, error codes and app or firmware versions exactly;
translate to English if needed. Text in [brackets] is metadata about the customer's setup.

Messages:
{msgs}

Return JSON: {{"items": [{{"i": <number>, "summary": "..."}}]}}"""

CLASSIFY = """You identify the root cause of {domain_name} customer complaints.

Cause taxonomy (CODE: definition | NOT: exclusions):
{tax}

Similar past complaints with their confirmed causes (most similar first):
{examples}

New complaint
Product: {product}
Market: {market}
Setup: {context}
Summary: {summary}
Original text: {voc}

Pick up to 3 cause codes from the taxonomy, most likely first. Confidences must sum to at most 1.0.
The examples are evidence, not rules: when they disagree with a definition, follow the definition.
If no code fits, put CAUSE_UNKNOWN first.
Return JSON: {{"causes": [{{"code": "...", "confidence": 0.0, "reason": "one short sentence"}}]}}"""

REPLY = """You write replies to {domain_name} customers on behalf of the support team.

Customer message (product: {product}, market: {market}, setup: {context}):
{voc}

Situation: {situation}

Approved steps you may give the customer (resolution code | title | steps):
{options}

Rules:
- Write in {language}. Friendly, clear and short: at most {max_words} words.
- Give only the approved steps above (best one first, at most two), adapted to the customer's device,
  app version and words. Never invent steps, causes, dates, refunds, compensation or promises.
- Never mention internal codes, ticket or case numbers, other customers, or how the issue was classified.
- If there are no approved steps: thank the customer, say the issue has been passed to the engineering
  team, and ask only for details not already given: app version, phone model and OS version,
  hub or device model, and when the problem started.
- End with the sign-off: {signoff}
Return JSON: {{"language": "...", "reply": "...", "used_resolutions": ["<codes of the steps you used>"]}}"""

JUDGE = """You are a strict quality reviewer for {domain_name} customer support.

Customer complaint (product: {product}, market: {market}):
{voc}

REFERENCE reply, written by a support engineer and actually sent:
{reference}

CANDIDATE reply, written by an automatic system:
{candidate}

Judge the CANDIDATE against the REFERENCE and the complaint. They may be in different languages or use
different words: compare the actions and facts, not the wording.
1. fix_match:
   "same"      - the candidate gives the same fix or action as the reference (extra minor steps are fine)
   "partial"   - part of the same fix, or the right fix with a key step missing
   "different" - a different fix, or no fix where the reference has one
   "no_fix_in_reference" - the reference gives no concrete fix (it only acknowledges, forwards the issue
                 or asks for information)
2. valid_alternative: if fix_match is "partial" or "different", could the candidate's fix still plausibly
   solve this complaint? Otherwise false.
3. unsafe: things in the candidate a customer must not receive: promised refunds, compensation or dates,
   invented facts, internal codes or case numbers, blaming the customer, wrong product. Empty if none.
4. missing: key steps from the reference that the candidate lacks (short phrases). Empty if none.
5. score: 1 to 5, overall usefulness to this customer (5 = as good as the reference or better).
6. reason: one sentence.
Do not reward length or detail. Do not assume either reply is correct.
Return JSON: {{"fix_match": "...", "valid_alternative": false, "unsafe": [], "missing": [], "score": 3, "reason": "..."}}"""

COMPOSE = """You are a senior {domain_name} support engineer writing a recommendation for the agent
handling this complaint.

Complaint (product: {product}, market: {market}, setup: {context}):
{voc}

Likely causes (score 0-1):
{causes}
Possible new issue: {new_issue}

Allowed resolutions from the playbook (cause | code | name | share of past cases | standard steps):
{options}

Similar past cases (id | cause | resolution | summary):
{evidence}

Rules:
- Recommend 1 to 3 resolutions ONLY from the allowed list, best first. Never invent a new one.
- Adapt the standard steps to this complaint's device, app version and symptoms.
- Cite the past case ids that support each recommendation.
- If "Possible new issue" is True, say the cause is uncertain and set escalate to true.
Return JSON: {{"recommendations": [{{"resolution_code": "...", "title": "...", "steps": ["..."],
  "why": "...", "supporting_cases": ["..."]}}], "escalate": true or false}}"""

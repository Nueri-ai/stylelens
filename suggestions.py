"""
suggestions.py
--------------
AI-powered outfit analysis powered by Claude.

Provides:
- Color theory explanation grounded in real principles (Itten, Albers, Munsell)
- Designer references (real names, real works)
- Specific, actionable fix suggestions when score < 70
- Occasion suitability (where to wear / where not to wear)
- Optional occasion-fit scoring when the user names an event

Requires the ANTHROPIC_API_KEY environment variable.
All API calls use prompt caching on the system prompt for efficiency.
"""

import json
import os
from typing import Dict, List, Optional

from config import CLAUDE_MAX_RETRIES, CLAUDE_MODEL, CLAUDE_TIMEOUT_S


# ── Prompts ───────────────────────────────────────────────────────────────────

def _garment_line(g: Dict) -> str:
    """One prompt line per garment, including secondary color for patterns."""
    line = f"  - {g['item'].title()}: {g['color_name'].title()} ({g['hex']})"
    if g.get("is_patterned") and g.get("secondary_color_name"):
        line += (f", patterned with {g['secondary_color_name'].title()}"
                 f" ({g.get('secondary_hex', '')})")
    return line


_SYSTEM = """You are a professional fashion color consultant and stylist with deep expertise in:

COLOR THEORY
- Itten's seven color contrasts (hue, value, saturation, simultaneous, complementary, warm-cool, extension)
- Albers' color interaction and simultaneous contrast
- The Munsell color system (hue, value, chroma)
- Classical color wheel relationships: complementary, analogous, triadic, split-complementary, tetradic
- Color temperature and its psychological effects
- Tonal dressing and monochromatic styling

FASHION HISTORY & DESIGNERS
- Coco Chanel (neutral palette mastery, the little black dress, beige and ivory codes)
- Yves Saint Laurent (color blocking, Mondrian collection 1966, the smoking suit)
- Valentino Garavani (signature Valentino Red, ivory and gold)
- Alexander McQueen (dramatic contrast, dark romanticism)
- Rei Kawakubo / Comme des Garçons (deconstruction, non-color)
- Giorgio Armani (greige, muted sophistication)
- Hubert de Givenchy (Audrey Hepburn's minimalist palette)
- Emilio Pucci (bold color patterns)
- Missoni (tonal knit color work)
- Zara Hadid, Rick Owens, Jil Sander (contemporary minimalism)

OCCASION DRESSING CODES
- Black tie, white tie, cocktail, smart casual, business formal, business casual, resort, athleisure
- Cultural and social context of color choices (mourning, celebration, power dressing)

Your job is to explain the WHY behind color harmony — not just label it, but explain the perceptual and cultural mechanisms at work. Always name real principles and real designers.

Respond ONLY with valid JSON. No markdown fences, no preamble, no explanation outside the JSON."""


def _build_analysis_prompt(
    garments: List[Dict],
    score: int,
    category: str,
    occasion: Optional[str],
) -> str:
    garment_lines = "\n".join(_garment_line(g) for g in garments)
    category_label = category.replace("_", " ").title()

    occasion_block = (
        f'\n\nThe wearer plans to wear this outfit to: "{occasion}"'
        if occasion else ""
    )
    occasion_json = (
        '"occasion_fit": {"score": <integer 1-10>, '
        '"verdict": "<Perfect fit | Good fit | Acceptable | Questionable | Poor fit>", '
        '"explanation": "<2-3 sentences explaining the fit — reference the relevant dress code, '
        'color psychology at play, and any social/cultural convention that makes this appropriate '
        'or inappropriate>"}'
        if occasion
        else '"occasion_fit": null'
    )

    fix_note = (
        "2-3 specific fix suggestions (score below 70 — fixes needed)"
        if score < 70
        else "1 tip to elevate this already well-harmonized look"
    )

    return f"""Analyze this outfit:

Detected garments:
{garment_lines}

Color harmony type: {category_label}
Harmony score: {score}/100
{occasion_block}

Return this exact JSON:
{{
  "color_theory": "<2-3 sentences explaining exactly WHY this color combination works or fails. Name the specific color theory mechanism: Is it simultaneous contrast making colors vibrate? Is it a value relationship problem (too similar in lightness)? Is it a warm-cool tension? A chromatic saturation mismatch? Reference Itten, Albers, Munsell, or other theorists where fitting. Be educational and precise.>",

  "designer_context": "<1-2 sentences connecting this palette to real fashion history. Name a specific designer and/or collection that exemplifies this color approach — e.g. 'YSL's 1966 Mondrian collection built color blocking on pure hue contrast exactly like this' or 'Armani built his empire on the kind of low-saturation tonal palette you see here'. Be specific, not generic.>",

  "fix_suggestions": [
    "<{fix_note}. Each suggestion MUST: (1) name a specific color by fashion name (e.g. ivory, burnt sienna, camel, dusty rose), (2) name a specific garment type to swap or add, (3) cite the color theory principle that makes the change work. Example: 'Swap the orange top for a camel knit — camel sits in the neutral-warm zone, eliminating the simultaneous contrast tension while maintaining warmth, a technique Chanel perfected in her 1920s jersey suits.'>"
  ],

  "suitable_occasions": [
    "<list 4-6 specific occasions, not just 'casual' or 'formal'. Good examples: 'weekend brunch at a cafe', 'contemporary art gallery opening', 'business casual Friday at a creative agency', 'first date at a rooftop bar'. Include the nuance.>"
  ],

  "avoid_occasions": [
    "<list 3-4 specific occasions where this outfit would be inappropriate. Include a brief reason grounded in dress codes or color conventions — e.g. 'black-tie gala (color is too casual for evening formality)' or 'conservative job interview in finance (palette reads as informal)'.>"
  ],

  {occasion_json}
}}"""


def _build_occasion_prompt(
    garments: List[Dict],
    score: int,
    category: str,
    occasion: str,
) -> str:
    items = ", ".join(
        f"{g['item'].title()} in {g['color_name'].title()}" for g in garments
    )
    return f"""Rate how suitable this outfit is for the stated occasion.

Outfit: {items}
Color harmony: {category.replace('_', ' ').title()} (score {score}/100)
Occasion: "{occasion}"

Return this exact JSON:
{{
  "score": <integer 1-10>,
  "verdict": "<Perfect fit | Good fit | Acceptable | Questionable | Poor fit>",
  "explanation": "<2-3 sentences. Reference the relevant dress code by name, explain what color or garment signals work in this context and what doesn't, and cite any cultural or social convention that applies. Be specific — not 'it looks nice' but 'the neutral palette reads as understated confidence, which aligns with the business-casual code, though the absence of a jacket may feel too relaxed in a conservative industry'.>"
}}"""


# ── Public API ────────────────────────────────────────────────────────────────

def get_outfit_analysis(
    garments: List[Dict],
    score: int,
    category: str,
    occasion: Optional[str] = None,
) -> Dict:
    """
    Full outfit analysis: color theory, designer context, fix suggestions,
    occasion suitability, and (optionally) occasion-fit scoring.

    Parameters
    ----------
    garments : list of dicts with keys 'item', 'color_name', 'hex'
    score    : harmony score 0-100 from score_outfit()
    category : palette category string from score_outfit()
    occasion : optional free-text occasion description from the user

    Returns
    -------
    dict with keys:
        color_theory, designer_context, fix_suggestions,
        suitable_occasions, avoid_occasions, occasion_fit
    """
    client = _get_client()
    prompt = _build_analysis_prompt(garments, score, category, occasion)

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1200,
        system=[{"type": "text", "text": _SYSTEM, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": prompt}],
    )

    return _parse_json(message.content[0].text)


def get_occasion_fit(
    garments: List[Dict],
    score: int,
    category: str,
    occasion: str,
) -> Dict:
    """
    Lightweight call — rates a single occasion fit without re-running
    the full outfit analysis.

    Returns
    -------
    dict with keys: score (int), verdict (str), explanation (str)
    """
    client = _get_client()
    prompt = _build_occasion_prompt(garments, score, category, occasion)

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=400,
        system=[{"type": "text", "text": _SYSTEM, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": prompt}],
    )

    return _parse_json(message.content[0].text)


# ── Internal helpers ──────────────────────────────────────────────────────────

_client = None


def _get_client():
    """Lazily create and reuse a single Anthropic client with timeout/retries."""
    global _client
    _check_api_key()
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            timeout=CLAUDE_TIMEOUT_S,
            max_retries=CLAUDE_MAX_RETRIES,
        )
    return _client


def _check_api_key() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Get a key at console.anthropic.com and run: "
            "export ANTHROPIC_API_KEY=sk-..."
        )


def _parse_json(raw: str) -> Dict:
    text = raw.strip()
    # Strip markdown fences if model adds them despite the instruction
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"AI returned unparseable content. First 300 chars: {text[:300]}"
        ) from exc

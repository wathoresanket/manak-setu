"""
LLM Rationale Engine (Groq API)
================================
Generates human-readable rationale and compliance checklists via Groq (Llama 3.1).
Uses raw HTTP requests for maximum Python 3.8 compatibility.
Falls back to template-based output if API is unavailable.
"""

from __future__ import annotations

import json
import os
import re
from typing import Optional

import requests

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.1-8b-instant"


def _get_api_key() -> Optional[str]:
    """Get Groq API key from environment."""
    return os.environ.get("GROQ_API_KEY", "").strip() or None


def generate_rationale(
    query: str,
    standards: list[dict],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
) -> dict:
    """
    Generate LLM-powered rationale for retrieved standards.

    Returns:
        {
            "rationales": {"IS XXX: YYYY": "reason text", ...},
            "compliance_summary": "overall summary",
            "confidence": "high" | "medium" | "low"
        }
    """
    key = api_key or _get_api_key()
    if not key:
        return _fallback_rationale(query, standards)

    standards_block = "\n".join(
        f"- {s['standard_id']}: {s['title']}. Scope: {s.get('scope', 'N/A')[:200]}"
        for s in standards[:5]
    )

    prompt = (
        f'An Indian Micro/Small Enterprise asked:\n"{query}"\n\n'
        f"These BIS standards were retrieved:\n{standards_block}\n\n"
        "For EACH standard, write a concise 1-2 sentence rationale explaining "
        "why it is relevant to the query. Then write a 2-sentence compliance summary.\n\n"
        "Respond ONLY with valid JSON in this exact format:\n"
        '{"rationales": {"IS XXX: YYYY": "rationale", ...}, '
        '"compliance_summary": "summary text", '
        '"confidence": "high or medium or low"}'
    )

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a BIS (Bureau of Indian Standards) compliance expert. "
                    "You help Micro and Small Enterprises understand which standards apply to their products. "
                    "Always respond with valid JSON only. Be specific and practical."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 800,
    }

    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=15)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        # Try to parse JSON from the response
        # Sometimes the LLM wraps it in ```json ... ```
        content = re.sub(r"^```json\s*", "", content.strip())
        content = re.sub(r"\s*```$", "", content.strip())
        result = json.loads(content)
        # Validate structure
        if "rationales" not in result:
            result["rationales"] = {}
        if "compliance_summary" not in result:
            result["compliance_summary"] = "Please review the recommended standards for your product."
        if "confidence" not in result:
            result["confidence"] = "medium"
        return result
    except Exception:
        return _fallback_rationale(query, standards)


def generate_compliance_checklist(
    query: str,
    primary_standards: list[dict],
    related_standards: list[dict],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
) -> list[dict]:
    """
    Generate a structured compliance checklist.

    Returns list of:
        {"standard_id": "...", "title": "...", "action": "...", "priority": "required"|"recommended"|"optional"}
    """
    key = api_key or _get_api_key()
    if not key:
        return _fallback_checklist(primary_standards, related_standards)

    all_stds = "\n".join(
        f"- {s['standard_id']}: {s['title']} (primary)" for s in primary_standards[:5]
    ) + "\n" + "\n".join(
        f"- {s['standard_id']}: {s['title']} (related)" for s in related_standards[:4]
    )

    prompt = (
        f'Product/Query: "{query}"\n\nStandards:\n{all_stds}\n\n'
        "Create a compliance checklist. For each standard, specify:\n"
        "- priority: 'required', 'recommended', or 'optional'\n"
        "- action: a short action item (e.g., 'Ensure chemical composition meets Table 1 limits')\n\n"
        "Respond with valid JSON array:\n"
        '[{"standard_id": "...", "title": "...", "action": "...", "priority": "required|recommended|optional"}, ...]'
    )

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a BIS compliance expert. Respond with valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 600,
    }

    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=15)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        content = re.sub(r"^```json\s*", "", content.strip())
        content = re.sub(r"\s*```$", "", content.strip())
        return json.loads(content)
    except Exception:
        return _fallback_checklist(primary_standards, related_standards)


# ---------------------------------------------------------------------------
# Fallbacks (no API needed)
# ---------------------------------------------------------------------------

def _fallback_rationale(query: str, standards: list[dict]) -> dict:
    rationales = {}
    for s in standards[:5]:
        scope = s.get("scope", "")
        if scope:
            rationales[s["standard_id"]] = (
                f"This standard covers {s['title'].lower()}. {scope[:150]}"
            )
        else:
            rationales[s["standard_id"]] = (
                f"This standard specifies requirements for {s['title'].lower()}, "
                f"categorized under {s.get('category', 'Building Materials')}."
            )
    return {
        "rationales": rationales,
        "compliance_summary": (
            f"Based on your query, {len(standards)} relevant BIS standards were identified. "
            f"The primary standard is {standards[0]['standard_id']} ({standards[0]['title']})."
        ),
        "confidence": "medium",
    }


def _fallback_checklist(primary: list[dict], related: list[dict]) -> list[dict]:
    items = []
    for s in primary[:5]:
        items.append({
            "standard_id": s["standard_id"],
            "title": s["title"],
            "action": f"Verify compliance with {s['standard_id']} requirements",
            "priority": "required",
        })
    for s in related[:4]:
        items.append({
            "standard_id": s["standard_id"],
            "title": s["title"],
            "action": f"Review {s['standard_id']} for additional requirements",
            "priority": "recommended",
        })
    return items

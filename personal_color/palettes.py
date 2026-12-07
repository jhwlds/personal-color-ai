"""Recommended color swatches per season (hex codes for UI)."""

from personal_color.config import SEASONS

PALETTES = {
    "spring": {
        "title": "Spring — warm & light",
        "colors": [
            "#F7E4C8",
            "#FFD4A3",
            "#E8A87C",
            "#C5E86C",
            "#7FDBDA",
            "#FF6F91",
            "#FFF5E1",
        ],
        "notes": "Coral, peach, warm light greens, clear warm pastels.",
    },
    "summer": {
        "title": "Summer — cool & soft",
        "colors": [
            "#B8C5D6",
            "#9DB4C0",
            "#E8DFF5",
            "#C9ADA7",
            "#A0C4FF",
            "#D8E2DC",
            "#6D6875",
        ],
        "notes": "Soft rose, dusty blue, lavender, muted cool tones.",
    },
    "autumn": {
        "title": "Autumn — warm & deep",
        "colors": [
            "#8B4513",
            "#C97C5D",
            "#D4A373",
            "#606C38",
            "#BC6C25",
            "#6B705C",
            "#A44A3F",
        ],
        "notes": "Rust, olive, camel, terracotta, deep warm neutrals.",
    },
    "winter": {
        "title": "Winter — cool & clear",
        "colors": [
            "#1B263B",
            "#415A77",
            "#E0E1DD",
            "#FF006E",
            "#3A86FF",
            "#FFFFFF",
            "#2B2D42",
        ],
        "notes": "True black/white, icy pink, royal blue, high contrast cool hues.",
    },
}


def palette_html(season: str) -> str:
    season = season.lower()
    if season not in PALETTES:
        return f"<p>Unknown season: {season}</p>"
    p = PALETTES[season]
    swatches = "".join(
        f'<span style="display:inline-block;width:36px;height:36px;margin:4px;'
        f'background:{c};border:1px solid #ccc;border-radius:4px;" title="{c}"></span>'
        for c in p["colors"]
    )
    return (
        f"<h4>{p['title']}</h4>"
        f"<div>{swatches}</div>"
        f"<p><em>{p['notes']}</em></p>"
    )


def season_choices():
    return SEASONS
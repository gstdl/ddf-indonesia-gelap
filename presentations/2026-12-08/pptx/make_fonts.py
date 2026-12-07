"""Static Hanken Grotesk TTFs for PowerPoint, cut from the deck's variable web font.

PowerPoint cannot select weights of a variable font, so each weight the deck uses becomes its own family
("Hanken Grotesk" holds 400 and 700; "Hanken Grotesk SemiBold" and "Hanken Grotesk Light" hold 600 and 300).
The italic web font is static 400 and is copied as the Italic style of "Hanken Grotesk".
Usage, from the repository root: uv run --with fonttools --with brotli python presentations/2026-12-08/pptx/make_fonts.py
"""

from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

HERE = Path(__file__).resolve().parent
WEB = HERE.parents[1] / "2026-12-03" / "assets" / "fonts"
OUT = HERE / "fonts"
# (file name, weight, family, subfamily). Subfamily "Bold" marks the bold style of the base family.
STATIC = [
    ("HankenGrotesk-Regular.ttf", 400, "Hanken Grotesk", "Regular"),
    ("HankenGrotesk-Bold.ttf", 700, "Hanken Grotesk", "Bold"),
    ("HankenGrotesk-SemiBold.ttf", 600, "Hanken Grotesk SemiBold", "Regular"),
    ("HankenGrotesk-Light.ttf", 300, "Hanken Grotesk Light", "Regular"),
]


def rename(font: TTFont, family: str, subfamily: str) -> None:
    """Set the family names PowerPoint reads (IDs 1, 2, 4, 6) and drop typographic names (16, 17)."""
    full = family if subfamily == "Regular" else f"{family} {subfamily}"
    names = font["name"]
    for record in list(names.names):
        if record.nameID in (16, 17, 25):
            names.removeNames(nameID=record.nameID)
    for name_id, value in {1: family, 2: subfamily, 3: full.replace(" ", "-"), 4: full, 6: full.replace(" ", "-")}.items():
        names.setName(value, name_id, 3, 1, 0x409)
        names.setName(value, name_id, 1, 0, 0)
    bold = subfamily == "Bold"
    italic = "Italic" in subfamily
    font["OS/2"].fsSelection = (font["OS/2"].fsSelection & ~0b1100001) | (0b100000 if bold else 0) | (1 if italic else 0) | (0 if bold or italic else 0b1000000)
    font["head"].macStyle = (1 if bold else 0) | (2 if italic else 0)


# Unicode ligature code points for the GSUB liga glyphs, so PowerPoint (which does not apply liga) can show them.
LIGATURE_CODEPOINTS = {0xFB00: "f_f", 0xFB01: "fi", 0xFB02: "fl", 0xFB03: "f_f_i", 0xFB04: "f_f_l"}


def map_ligatures(font: TTFont) -> None:
    glyphs = set(font.getGlyphOrder())
    for table in font["cmap"].tables:
        if table.isUnicode():
            for code, glyph in LIGATURE_CODEPOINTS.items():
                if glyph not in glyphs:
                    raise ValueError(f"font has no glyph {glyph}")
                table.cmap[code] = glyph


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for file_name, weight, family, subfamily in STATIC:
        font = instantiateVariableFont(TTFont(WEB / "HankenGrotesk-latin.woff2"), {"wght": weight}, updateFontNames=False)
        font["OS/2"].usWeightClass = weight
        rename(font, family, subfamily)
        map_ligatures(font)
        font.flavor = None
        font.save(OUT / file_name)
    italic = TTFont(WEB / "HankenGrotesk-Italic-latin.woff2")
    rename(italic, "Hanken Grotesk", "Italic")
    map_ligatures(italic)
    italic.flavor = None
    italic.save(OUT / "HankenGrotesk-Italic.ttf")
    print(f"wrote {len(STATIC) + 1} fonts to {OUT}")


if __name__ == "__main__":
    main()

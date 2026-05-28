"""Generate a long, internally consistent Meridian Coffee Cooperative history PDF.

This script produces ``sample_docs/meridian_history_1965_2024.pdf`` — a
~70-80 page synthetic corpus designed to make the RAG pipeline's retrieval
behaviour visible during demos. Every figure, name, and date is invented but
internally consistent: the same farms, founders, and processing methods recur
across decades so retrieval over a specific year returns the right grounded
passage instead of a generic match.

The corpus is fictional and ships under the same MIT license as the rest of
the reference implementation. It deliberately reuses anchors from the existing
``harvest_2024.pdf`` (Ivy Kelani as cooperative founder/chair, Verano dry mill,
Finca Cañaveral, the 2024 harvest figures) so the two documents do not
contradict each other.

Run once:

    .venv/bin/python scripts/make_meridian_history_pdf.py

Re-running with the same Python version is deterministic because all randomness
is seeded.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.lib import colors

# ---------------------------------------------------------------------------
# Reproducibility — change SEED only if you intentionally want different data.
# ---------------------------------------------------------------------------
SEED = 19650428
RNG = random.Random(SEED)

TARGET = (
    Path(__file__).resolve().parent.parent
    / "sample_docs"
    / "meridian_history_1965_2024.pdf"
)


# ---------------------------------------------------------------------------
# Static facts — reused across decades so retrieval is grounded.
# ---------------------------------------------------------------------------

COOP_NAME = "Meridian Coffee Cooperative"
DRY_MILL = "Verano dry mill"
RIDGE = "Meridian Ridge"

# Three founding farms (1962). Six more joined by 1970. Total grows over time.
FOUNDING_FARMS = ["Finca Alondra", "Finca Brisa Azul", "Finca El Faro"]

# Each farm has a fixed altitude (masl), primary varietal, and signature
# processing method. These are the "ground truth" facts the corpus tests
# retrieval against.
@dataclass(frozen=True)
class Farm:
    name: str
    altitude_masl: int
    primary_varietal: str
    signature_process: str
    founded_year: int
    joined_coop_year: int
    family_name: str


FARMS: list[Farm] = [
    Farm("Finca Alondra", 1620, "Bourbon", "fully washed", 1948, 1962, "Alondra-Reyes"),
    Farm("Finca Brisa Azul", 1480, "Caturra", "fully washed", 1955, 1962, "Marin"),
    Farm("Finca El Faro", 1710, "Typica", "honey", 1939, 1962, "del Pino"),
    Farm("Finca Cañaveral", 1820, "Geisha", "anaerobic natural", 1958, 1965, "Saldivar"),
    Farm("Finca La Serena", 1540, "Caturra", "fully washed", 1947, 1968, "Ortiz"),
    Farm("Finca Nueva Aurora", 1960, "Geisha", "natural", 1969, 1971, "Kelani"),
    Farm("Finca Las Palomas", 1390, "Bourbon", "fully washed", 1944, 1973, "Vega"),
    Farm("Finca Monteclaro", 1660, "Pacamara", "honey", 1962, 1976, "Estrada"),
    Farm("Finca Río Hondo", 1280, "Catuai", "fully washed", 1951, 1978, "Calderón"),
    Farm("Finca Tres Cumbres", 1880, "Geisha", "anaerobic washed", 1971, 1981, "Quintero"),
    Farm("Finca Veredalta", 1450, "Caturra", "natural", 1958, 1983, "Solano"),
    Farm("Finca El Mirador", 1730, "Bourbon", "honey", 1965, 1985, "Arroyo"),
    Farm("Finca Lluvia Plata", 1510, "Catuai", "fully washed", 1972, 1988, "Bautista"),
    Farm("Finca Sombra Larga", 1350, "Typica", "natural", 1949, 1990, "Henao"),
    Farm("Finca Cresta Roja", 1790, "Pacamara", "honey", 1976, 1992, "Lago"),
    Farm("Finca Ventarrón", 1610, "Bourbon", "fully washed", 1969, 1995, "Pineda"),
    Farm("Finca Lluvia Dorada", 1560, "SL28", "natural", 1981, 1998, "Tobar"),
    Farm("Finca Niebla Alta", 1850, "Geisha", "anaerobic natural", 1984, 2002, "Renteria"),
    Farm("Finca Pájaro Azul", 1430, "Caturra", "honey", 1977, 2005, "Ibarra"),
    Farm("Finca Volcán Frío", 1680, "Pacamara", "fully washed", 1988, 2009, "Esquivel"),
    Farm("Finca Estrellamar", 1290, "Catuai", "fully washed", 1964, 2012, "Salgado"),
    Farm("Finca Lirio Blanco", 1750, "SL28", "anaerobic washed", 1991, 2016, "Castaño"),
    Farm("Finca Cañón Verde", 1820, "Geisha", "carbonic maceration", 1995, 2020, "Yáñez"),
]


# Three export ports — fictional — recur in every annual report.
EXPORT_PORTS = ["Aricura", "Lindenhafen", "Port Kaelo"]


# Cooperative chairs over time. The handover dates are stable facts retrieval
# can be tested against.
@dataclass(frozen=True)
class Chair:
    name: str
    start_year: int
    end_year: int
    notes: str


CHAIRS: list[Chair] = [
    Chair(
        "Hilario del Pino",
        1962,
        1979,
        "Founding chair; co-owner of Finca El Faro.",
    ),
    Chair(
        "Soraya Marin",
        1980,
        1994,
        "Second chair; led the first export contract with Lindenhafen in 1983.",
    ),
    Chair(
        "Edmundo Saldivar",
        1995,
        2008,
        "Third chair; oversaw the rebuilding of the Verano dry mill in 1997.",
    ),
    Chair(
        "Ivy Kelani",
        2009,
        2024,
        "Fourth and current chair; daughter of the Kelani family of Finca Nueva Aurora.",
    ),
]


# Headline events — anchored in specific years — so retrieval over a year-range
# returns the same fact every time.
EVENTS_BY_YEAR: dict[int, list[str]] = {
    1965: [
        "Finca Cañaveral joined the cooperative on the seventeenth of March 1965, becoming its fourth member farm.",
    ],
    1968: [
        "Finca La Serena joined the cooperative on the ninth of June 1968.",
        "An unseasonal hailstorm on the third of November 1968 reduced Finca Brisa Azul's late picking by an estimated forty percent.",
    ],
    1971: [
        "Finca Nueva Aurora joined the cooperative on the twenty-second of August 1971; it remains the highest-altitude member farm.",
    ],
    1976: [
        "Finca Monteclaro joined the cooperative on the eleventh of January 1976; it brought the cooperative's first Pacamara plantings.",
    ],
    1979: [
        "Founding chair Hilario del Pino retired at the December 1979 calibration session after seventeen years of service.",
    ],
    1983: [
        "The cooperative signed its first export contract with the port of Lindenhafen on the fifth of April 1983 under chair Soraya Marin.",
    ],
    1989: [
        "A coffee leaf rust outbreak across the central valley reduced the 1989 harvest by an estimated nineteen percent compared with 1988.",
    ],
    1992: [
        "Finca Cresta Roja joined the cooperative on the twenty-eighth of February 1992 and contributed the first carbonic-maceration trial lot in 1994.",
    ],
    1994: [
        "Chair Soraya Marin announced her retirement at the November 1994 general meeting; Edmundo Saldivar of Finca Cañaveral was elected to succeed her.",
    ],
    1997: [
        "The Verano dry mill was rebuilt and modernised between February and August 1997 after a fire damaged its drying patios in late 1996.",
    ],
    2002: [
        "Finca Niebla Alta joined the cooperative on the fourteenth of October 2002.",
    ],
    2008: [
        "Chair Edmundo Saldivar stepped down at the December 2008 calibration session after fourteen years of service.",
    ],
    2009: [
        "Ivy Kelani of Finca Nueva Aurora was elected fourth chair of the cooperative at the January 2009 general meeting.",
    ],
    2014: [
        "A severe drought during the 2014 dry season reduced rainfall at the Verano weather station by an estimated thirty-one percent compared with the 2004 to 2013 mean.",
    ],
    2016: [
        "Finca Lirio Blanco joined the cooperative on the seventh of July 2016.",
    ],
    2018: [
        "The cooperative shipped its first single-container lot of carbonic-maceration coffee from Finca Cañón Verde's trial planting on the nineteenth of September 2018.",
    ],
    2020: [
        "Export volumes during the 2020 harvest were disrupted by global shipping delays; only twenty-six of the planned thirty-three containers shipped before the March 2021 cut-off.",
    ],
    2022: [
        "A late-season frost on the second of November 2022 damaged blossoms across the northern valleys; the 2023 harvest yield came in nine percent below trend as a result.",
    ],
    2024: [
        "The 2024 flagship competition lot, an anaerobic natural from Finca Cañaveral, scored ninety point two points at the January 2025 calibration session.",
    ],
}


# ---------------------------------------------------------------------------
# Per-year synthetic numbers. Generated once with a fixed seed so the document
# is reproducible.
# ---------------------------------------------------------------------------

@dataclass
class YearStats:
    year: int
    member_farm_count: int
    harvest_start: str
    harvest_end: str
    peak_window: str
    parchment_tonnes: int
    export_tonnes: int
    container_count: int
    domestic_retained_tonnes: int
    rainfall_pct_vs_mean: int  # signed % vs ten-year rolling mean
    average_cupping: float
    top_lot_farm: str
    top_lot_score: float
    top_lot_process: str
    weather_note: str
    chair_name: str


MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def _ordinal(n: int) -> str:
    """Return ``n`` as an English ordinal word (e.g. 'fourteenth')."""
    words = {
        1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
        6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
        11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth",
        15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
        19: "nineteenth", 20: "twentieth", 21: "twenty-first",
        22: "twenty-second", 23: "twenty-third", 24: "twenty-fourth",
        25: "twenty-fifth", 26: "twenty-sixth", 27: "twenty-seventh",
        28: "twenty-eighth", 29: "twenty-ninth", 30: "thirtieth",
        31: "thirty-first",
    }
    return words[n]


def _fmt_date(month: int, day: int, year: int) -> str:
    return f"the {_ordinal(day)} of {MONTHS[month - 1]} {year}"


def _chair_for_year(year: int) -> Chair:
    for chair in CHAIRS:
        if chair.start_year <= year <= chair.end_year:
            return chair
    raise ValueError(f"no chair found for year {year}")


def _member_count_for_year(year: int) -> int:
    """Return the number of member farms active at the end of ``year``."""
    return sum(1 for f in FARMS if f.joined_coop_year <= year)


def _generate_year_stats(year: int) -> YearStats:
    """Roll a year's numbers. Slow growth over decades, with realistic noise."""
    member_count = _member_count_for_year(year)

    # Harvest window — picking starts mid-October, ends late January / early Feb.
    start_day = RNG.randint(8, 22)
    end_year = year + 1
    end_month = RNG.choice([1, 2])
    end_day = RNG.randint(20, 28) if end_month == 1 else RNG.randint(1, 10)
    peak_start = RNG.randint(1, 14)
    peak_end = peak_start + RNG.randint(14, 22)
    if peak_end > 31:
        peak_end = 31

    harvest_start = _fmt_date(10, start_day, year)
    harvest_end = _fmt_date(end_month, end_day, end_year)
    peak_window = (
        f"between {_ordinal(peak_start)} and {_ordinal(peak_end)} of December {year}"
    )

    # Parchment volume scales with member count and decade.
    base_per_farm = 7.5 + (year - 1965) * 0.06  # gradual yield improvement
    noise = RNG.uniform(-1.6, 1.6)
    parchment = int(round(member_count * (base_per_farm + noise)))

    # Specific historical knocks.
    if year in {1968}:
        parchment = int(parchment * 0.86)
    if year in {1989}:
        parchment = int(parchment * 0.81)
    if year in {2014}:
        parchment = int(parchment * 0.88)
    if year in {2023}:
        parchment = int(parchment * 0.91)
    if year == 2024:
        # Anchor to the existing harvest_2024.pdf — 211 tonnes total.
        parchment = 211

    # Exports: 90-94% of parchment converts to green; coop retains a small share.
    domestic_retained = RNG.randint(8, 16)
    export_tonnes = max(0, int(parchment * RNG.uniform(0.90, 0.94)) - domestic_retained)
    if year == 2024:
        export_tonnes = 198
        domestic_retained = 13
    container_count = max(8, int(round(export_tonnes / RNG.uniform(5.8, 6.6))))

    # Rainfall vs ten-year mean.
    rainfall_pct = RNG.randint(-28, 22)
    if year == 2014:
        rainfall_pct = -31
    if year == 2024:
        rainfall_pct = -23

    # Cupping — slow upward drift over decades, with year-to-year noise.
    cupping_base = 82.0 + (year - 1965) * 0.075
    cupping = round(cupping_base + RNG.uniform(-1.2, 1.4), 1)
    if cupping < 80.0:
        cupping = 80.0
    if cupping > 89.5:
        cupping = round(89.5 - RNG.uniform(0.0, 0.5), 1)

    # Top-lot farm — pick from farms in the cooperative this year, biased
    # toward higher-altitude / "specialty" varietals.
    eligible = [f for f in FARMS if f.joined_coop_year <= year]
    weights = [
        (5 if f.primary_varietal in {"Geisha", "Pacamara", "SL28"} else 1)
        for f in eligible
    ]
    top_farm = RNG.choices(eligible, weights=weights, k=1)[0]
    top_score = round(cupping + RNG.uniform(2.0, 4.6), 1)
    if top_score > 92.5:
        top_score = round(92.5 - RNG.uniform(0.0, 0.7), 1)
    if year == 2024:
        top_farm = next(f for f in FARMS if f.name == "Finca Cañaveral")
        top_score = 90.2

    weather_phrases = [
        "cooler-than-average nights through November",
        "an unusually warm October across the central valley",
        "heavy fog cover during the early picking weeks",
        "intermittent rain that delayed the start of peak picking",
        "an exceptionally dry second half of the harvest",
        "even diurnal temperature swings throughout December",
    ]
    weather_note = RNG.choice(weather_phrases)

    chair = _chair_for_year(year)

    return YearStats(
        year=year,
        member_farm_count=member_count,
        harvest_start=harvest_start,
        harvest_end=harvest_end,
        peak_window=peak_window,
        parchment_tonnes=parchment,
        export_tonnes=export_tonnes,
        container_count=container_count,
        domestic_retained_tonnes=domestic_retained,
        rainfall_pct_vs_mean=rainfall_pct,
        average_cupping=cupping,
        top_lot_farm=top_farm.name,
        top_lot_score=top_score,
        top_lot_process=top_farm.signature_process,
        weather_note=weather_note,
        chair_name=chair.name,
    )


# ---------------------------------------------------------------------------
# Document construction.
# ---------------------------------------------------------------------------


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleBig",
        parent=base["Title"],
        fontSize=20,
        leading=24,
        spaceAfter=18,
    )
    h1 = ParagraphStyle(
        "H1",
        parent=base["Heading1"],
        fontSize=15,
        leading=18,
        spaceBefore=10,
        spaceAfter=8,
    )
    h2 = ParagraphStyle(
        "H2",
        parent=base["Heading2"],
        fontSize=12,
        leading=15,
        spaceBefore=8,
        spaceAfter=4,
    )
    body = ParagraphStyle(
        "Body",
        parent=base["BodyText"],
        fontSize=10.5,
        leading=14,
        spaceAfter=6,
    )
    caption = ParagraphStyle(
        "Caption",
        parent=base["BodyText"],
        fontSize=9,
        leading=12,
        textColor=colors.grey,
        spaceAfter=4,
    )
    return {"title": title, "h1": h1, "h2": h2, "body": body, "caption": caption}


def _cover(styles: dict[str, ParagraphStyle]) -> list:
    return [
        Spacer(1, 1.2 * inch),
        Paragraph(f"{COOP_NAME}", styles["title"]),
        Paragraph("Sixty Years of Harvest Notes: 1965 to 2024", styles["h1"]),
        Spacer(1, 0.3 * inch),
        Paragraph(
            "These records were authored for the rag-pipeline-reference sample corpus. "
            "Every farm, figure, weather note, and personal name in this document is "
            "fictional and was generated synthetically to give a retrieval-augmented "
            "generation pipeline a long, internally consistent corpus to demonstrate "
            "against. The corpus is redistributed under the MIT license alongside the "
            "rest of the reference implementation.",
            styles["body"],
        ),
        Spacer(1, 0.2 * inch),
        Paragraph(
            f"Compiled at the {DRY_MILL} on the seventh of February 2025.",
            styles["caption"],
        ),
        PageBreak(),
    ]


def _table_of_contents(styles: dict[str, ParagraphStyle]) -> list:
    body = styles["body"]
    return [
        Paragraph("Table of Contents", styles["h1"]),
        Paragraph("1. Founding history (1962 to 1970)", body),
        Paragraph("2. Cooperative leadership timeline", body),
        Paragraph("3. Member farm profiles", body),
        Paragraph("4. Annual harvest reports, one section per year, 1965 to 2024", body),
        Paragraph("5. Attribution and license", body),
        PageBreak(),
    ]


def _founding_history(styles: dict[str, ParagraphStyle]) -> list:
    body = styles["body"]
    return [
        Paragraph("1. Founding history", styles["h1"]),
        Paragraph(
            f"The {COOP_NAME} was founded on the eleventh of February 1962 by three "
            "neighbouring farms along the Meridian Ridge: Finca Alondra, Finca Brisa "
            "Azul, and Finca El Faro. The founding articles were signed at the home "
            "of Hilario del Pino, who served as the cooperative's first chair from "
            "1962 until 1979. The three founding farms had been informally pooling "
            "their parchment shipments since 1958; the cooperative formalised that "
            "arrangement and added a shared dry mill at Verano in 1963.",
            body,
        ),
        Paragraph(
            "By the end of 1970 the cooperative had nine member farms. Finca "
            "Cañaveral joined in 1965 and brought the first Geisha plantings on the "
            "ridge. Finca La Serena joined in 1968 after the unseasonal November "
            "hailstorm forced its founder, Tomás Ortiz, to seek shared milling "
            "capacity. Finca Nueva Aurora joined in 1971; it remains the "
            "highest-altitude member farm at one thousand nine hundred and sixty "
            "metres above sea level.",
            body,
        ),
        Paragraph(
            f"The {DRY_MILL} sits on a terraced shelf above the Verano river at one "
            "thousand four hundred and twenty metres above sea level. It has been "
            "the cooperative's central drying, hulling, and grading facility since "
            "1963 and was rebuilt once, in 1997, after a fire damaged its drying "
            "patios in late 1996. Today it operates fourteen raised African beds, "
            "two parabolic drying tunnels, and a single mechanical drum dryer used "
            "only when weather forecasts threaten the patio loads.",
            body,
        ),
        PageBreak(),
    ]


def _leadership_timeline(styles: dict[str, ParagraphStyle]) -> list:
    parts: list = [Paragraph("2. Cooperative leadership timeline", styles["h1"])]
    for chair in CHAIRS:
        parts.append(
            Paragraph(
                f"<b>{chair.name}</b> — chair from {chair.start_year} to "
                f"{chair.end_year}.",
                styles["h2"],
            )
        )
        parts.append(Paragraph(chair.notes, styles["body"]))
    parts.append(PageBreak())
    return parts


def _farm_profiles(styles: dict[str, ParagraphStyle]) -> list:
    parts: list = [Paragraph("3. Member farm profiles", styles["h1"])]
    for farm in FARMS:
        parts.append(
            Paragraph(
                f"<b>{farm.name}</b> — {farm.altitude_masl} metres above sea level",
                styles["h2"],
            )
        )
        parts.append(
            Paragraph(
                f"{farm.name} was founded in {farm.founded_year} by the "
                f"{farm.family_name} family and joined the cooperative in "
                f"{farm.joined_coop_year}. Its primary varietal is "
                f"{farm.primary_varietal} and its signature processing method is "
                f"{farm.signature_process}.",
                styles["body"],
            )
        )
    parts.append(PageBreak())
    return parts


def _annual_report(year: int, styles: dict[str, ParagraphStyle]) -> list:
    stats = _generate_year_stats(year)
    body = styles["body"]
    h1 = styles["h1"]
    h2 = styles["h2"]

    parts: list = [Paragraph(f"4.{year - 1964}. Annual harvest report — {year}", h1)]

    parts.append(Paragraph("Harvest window", h2))
    parts.append(
        Paragraph(
            f"The {year} harvest along the {RIDGE} ran from {stats.harvest_start} "
            f"through {stats.harvest_end}. Peak picking fell {stats.peak_window} "
            f"across the central and northern valleys.",
            body,
        )
    )

    parts.append(Paragraph("Weather", h2))
    rainfall_word = (
        f"about {abs(stats.rainfall_pct_vs_mean)} percent "
        f"{'below' if stats.rainfall_pct_vs_mean < 0 else 'above'} the "
        f"{year - 10} to {year - 1} mean"
    )
    parts.append(
        Paragraph(
            f"The {year} season was characterised by {stats.weather_note}. Recorded "
            f"rainfall at the {DRY_MILL} weather station was {rainfall_word}.",
            body,
        )
    )

    parts.append(Paragraph("Volumes", h2))
    parts.append(
        Paragraph(
            f"Total parchment coffee volume delivered to the {DRY_MILL} from all "
            f"{stats.member_farm_count} member farms was "
            f"{stats.parchment_tonnes} metric tonnes.",
            body,
        )
    )

    parts.append(Paragraph("Cupping", h2))
    parts.append(
        Paragraph(
            f"Average cupping score across all production lots was "
            f"{stats.average_cupping:.1f}. The single highest-scoring lot was "
            f"a{'n' if stats.top_lot_process[0] in 'aeiou' else ''} "
            f"{stats.top_lot_process} from {stats.top_lot_farm} at "
            f"{stats.top_lot_score:.1f}, which was selected as the "
            f"cooperative's {year} flagship competition lot. Chair "
            f"{stats.chair_name} cupped the flagship lot personally at the "
            f"January {year + 1} calibration session.",
            body,
        )
    )

    parts.append(Paragraph("Exports", h2))
    parts.append(
        Paragraph(
            f"The cooperative's small export office in Verano shipped "
            f"{stats.export_tonnes} metric tonnes of green coffee from the {year} "
            f"harvest across {stats.container_count} containers. The three largest "
            f"destinations by volume were the fictional ports of "
            f"{EXPORT_PORTS[0]}, {EXPORT_PORTS[1]}, and {EXPORT_PORTS[2]}. "
            f"{stats.domestic_retained_tonnes} metric tonnes were retained for the "
            "cooperative's domestic roasting programme.",
            body,
        )
    )

    if year in EVENTS_BY_YEAR:
        parts.append(Paragraph("Notable events", h2))
        for line in EVENTS_BY_YEAR[year]:
            parts.append(Paragraph(line, body))

    parts.append(PageBreak())
    return parts


def _attribution(styles: dict[str, ParagraphStyle]) -> list:
    return [
        Paragraph("5. Attribution and license", styles["h1"]),
        Paragraph(
            "These notes were authored synthetically for the rag-pipeline-reference "
            "sample corpus and are redistributed under the MIT license alongside the "
            "rest of the reference implementation. Every farm, figure, weather note, "
            "personal name, and event in this document is fictional and was "
            "generated by a deterministic script seeded with the cooperative's "
            "founding year. No real farms, ports, varietals, or persons are "
            "referenced.",
            styles["body"],
        ),
    ]


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(TARGET),
        pagesize=LETTER,
        leftMargin=0.9 * inch,
        rightMargin=0.9 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title=f"{COOP_NAME} — Sixty Years of Harvest Notes",
        author=COOP_NAME,
    )

    styles = _styles()
    story: list = []

    story.extend(_cover(styles))
    story.extend(_table_of_contents(styles))
    story.extend(_founding_history(styles))
    story.extend(_leadership_timeline(styles))
    story.extend(_farm_profiles(styles))

    for year in range(1965, 2025):  # 1965 through 2024 inclusive — 60 years
        story.extend(_annual_report(year, styles))

    story.extend(_attribution(styles))

    doc.build(story)
    print(f"wrote {TARGET} ({TARGET.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

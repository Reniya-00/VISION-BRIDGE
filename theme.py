"""
VisionBridge colour themes.

To change the website colours, set ACTIVE_THEME to one of the names in THEMES,
and put the same theme's "accent" colour as primaryColor in .streamlit/config.toml
(that colours sliders, radio buttons, checkboxes and tags).
"""

THEMES = {
    "Emerald": {
        "sidebar": "#0F3D33",
        "sidebar_line": "#2C5E52",
        "background": "#F4FAF7",
        "text": "#16302A",
        "heading": "#0F3D33",
        "accent": "#0E9F6E",
        "accent_dark": "#0B7A55",
        "hero_from": "#0F3D33",
        "hero_to": "#0E9F6E",
        "hero_text": "#D7F5E9",
        "muted": "#5F7A72",
        "chart": ["#0E9F6E", "#F59E0B", "#6366F1", "#EC4899", "#14B8A6"],
    },
    "Charcoal & Orange": {
        "sidebar": "#1F2328",
        "sidebar_line": "#3A4048",
        "background": "#F7F7F5",
        "text": "#202124",
        "heading": "#1F2328",
        "accent": "#EA6A12",
        "accent_dark": "#C2560C",
        "hero_from": "#1F2328",
        "hero_to": "#EA6A12",
        "hero_text": "#FCE3D2",
        "muted": "#6B6F76",
        "chart": ["#EA6A12", "#374151", "#F59E0B", "#10B981", "#8B5CF6"],
    },
    "Royal Purple": {
        "sidebar": "#2E1A47",
        "sidebar_line": "#4A3366",
        "background": "#F7F5FB",
        "text": "#251838",
        "heading": "#2E1A47",
        "accent": "#7C3AED",
        "accent_dark": "#5B21B6",
        "hero_from": "#2E1A47",
        "hero_to": "#7C3AED",
        "hero_text": "#E9DDFD",
        "muted": "#6F6380",
        "chart": ["#7C3AED", "#F59E0B", "#EC4899", "#10B981", "#A78BFA"],
    },
    "Teal & Coral": {
        "sidebar": "#134E4A",
        "sidebar_line": "#2F6B66",
        "background": "#F5FAF9",
        "text": "#163533",
        "heading": "#134E4A",
        "accent": "#E85D4F",
        "accent_dark": "#C2453A",
        "hero_from": "#134E4A",
        "hero_to": "#2A9D8F",
        "hero_text": "#D5F1EE",
        "muted": "#5E7775",
        "chart": ["#2A9D8F", "#E85D4F", "#F4A261", "#264653", "#E9C46A"],
    },
    "Wine Red": {
        "sidebar": "#4A1426",
        "sidebar_line": "#6B2D41",
        "background": "#FBF6F7",
        "text": "#2E1119",
        "heading": "#4A1426",
        "accent": "#B8325A",
        "accent_dark": "#8E2244",
        "hero_from": "#4A1426",
        "hero_to": "#B8325A",
        "hero_text": "#F8DCE5",
        "muted": "#7A6268",
        "chart": ["#B8325A", "#F59E0B", "#6B7280", "#10B981", "#E879A6"],
    },
    "Navy (original)": {
        "sidebar": "#10213D",
        "sidebar_line": "#314663",
        "background": "#F3F6FB",
        "text": "#17243B",
        "heading": "#142B50",
        "accent": "#1753A3",
        "accent_dark": "#103D7B",
        "hero_from": "#10284D",
        "hero_to": "#1D5599",
        "hero_text": "#D9E8FA",
        "muted": "#60718A",
        "chart": ["#1753A3", "#F59E0B", "#13A878", "#E6A23C", "#5B8DEF"],
    },
}

ACTIVE_THEME = "Royal Purple"


def colors(name: str | None = None) -> dict:
    return THEMES[name or ACTIVE_THEME]


def apply_chart_colors(name: str | None = None) -> None:
    """Make every Plotly chart use the theme's colours."""

    import plotly.express as px

    px.defaults.color_discrete_sequence = colors(name)["chart"]


def css(name: str | None = None) -> str:
    """The dashboard's style sheet for a theme."""

    c = colors(name)

    return f"""
<style>
.stApp {{
    background: {c["background"]};
    color: {c["text"]};
}}

[data-testid="stSidebar"] {{
    background: {c["sidebar"]};
}}

[data-testid="stSidebar"] * {{
    color: #FFFFFF !important;
}}

[data-testid="stSidebar"] hr {{
    border-color: {c["sidebar_line"]};
}}

[data-testid="stSidebarNav"] a[aria-current="page"] {{
    background: {c["accent"]}55;
}}

h1, h2, h3 {{
    color: {c["heading"]};
}}

.hero {{
    background: linear-gradient(120deg, {c["hero_from"]}, {c["hero_to"]});
    padding: 26px;
    border-radius: 16px;
    color: white;
    margin-bottom: 22px;
}}

.hero h2 {{
    color: white;
    margin: 0;
}}

.hero p {{
    color: {c["hero_text"]};
    margin-top: 8px;
}}

div[data-testid="stMetric"] {{
    background: white;
    border: 1px solid {c["accent"]}22;
    border-left: 4px solid {c["accent"]};
    border-radius: 13px;
    padding: 17px;
}}

div[data-testid="stMetricLabel"] {{
    color: {c["muted"]};
}}

div[data-testid="stMetricValue"] {{
    color: {c["heading"]};
}}

.stButton button, .stDownloadButton button, .stFormSubmitButton button {{
    border-radius: 8px;
}}

div.stButton > button[kind="primary"],
div.stDownloadButton > button[kind="primary"] {{
    background: {c["accent"]};
    border: none;
    color: white;
}}

div.stButton > button[kind="primary"]:hover,
div.stDownloadButton > button[kind="primary"]:hover {{
    background: {c["accent_dark"]};
    color: white;
}}

[data-testid="stDataFrame"] {{
    border-radius: 10px;
}}

.footer {{
    text-align: center;
    padding: 20px;
    color: {c["muted"]};
    font-size: 13px;
}}
</style>
"""

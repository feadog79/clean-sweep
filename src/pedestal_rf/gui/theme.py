"""Central design tokens for Pedestal RF (dark UI, light/print exports, and plot traces)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemeTokens:
    """Named color tokens shared across widgets, stylesheets, plots, and PDF reports."""

    bg_base: str
    bg_panel: str
    bg_raised: str
    bg_input: str
    bg_plot: str
    divider: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str             # Non-text accents only: focus rings, toggle tracks, icons, borders
    accent_fill: str        # Solid fill behind white text (buttons, active pills) >= 4.5:1
    accent_fill_hover: str
    accent_text: str        # Small blue text and links on dark surfaces >= 4.5:1
    on_accent: str
    success: str
    success_bg: str
    warning: str
    warning_bg: str
    danger: str
    danger_bg: str
    trace_max: str          # Non-blue plot trace colors
    trace_avg: str
    trace_live: str
    grid_line: str
    toggle_off_track: str
    knob_off: str
    knob_on: str
    tband_fill_rgba: tuple[int, int, int, int]
    tv_fill_rgba: tuple[int, int, int, int]
    lmr_fill_rgba: tuple[int, int, int, int]
    caution_line_rgba: tuple[int, int, int, int]
    hud_bg_rgba: tuple[int, int, int, int]
    hud_border_rgba: tuple[int, int, int, int]
    overlay_safe_rgba: tuple[int, int, int, int]
    overlay_safe_border: str
    overlay_safe_text: str
    overlay_ism_rgba: tuple[int, int, int, int]
    overlay_ism_border: str
    overlay_ism_text: str
    overlay_broadcast_rgba: tuple[int, int, int, int]
    overlay_broadcast_border: str
    overlay_broadcast_text: str
    overlay_prohibited_rgba: tuple[int, int, int, int]
    overlay_prohibited_border: str
    overlay_prohibited_text: str
    overlay_lmr_rgba: tuple[int, int, int, int]
    overlay_lmr_border: str
    overlay_lmr_text: str
    overlay_tband_border: str
    overlay_tband_text: str
    max_fill_rgba_top: tuple[int, int, int, int]
    max_fill_rgba_mid: tuple[int, int, int, int]
    max_fill_rgba_bot: tuple[int, int, int, int]
    cursor_crosshair: str
    peak_dot_bg: str
    peak_dot_border: str
    join_tick: str
    disabled_text: str
    disabled_bg: str
    info_bg: str


DARK = ThemeTokens(
    bg_base="#1E222A",
    bg_panel="#242933",
    bg_raised="#2C323E",
    bg_input="#333A48",
    bg_plot="#151820",
    divider="#3A4252",
    text_primary="#CBD5E1",
    text_secondary="#9BA8BC",
    text_muted="#7D8B9F",
    accent="#3B82F6",
    accent_fill="#2563EB",
    accent_fill_hover="#1D4ED8",
    accent_text="#60A5FA",
    on_accent="#FFFFFF",
    success="#4ADE80",
    success_bg="#193228",
    warning="#FBBF24",
    warning_bg="#382B16",
    danger="#F87171",
    danger_bg="#3B1E24",
    # Plot traces strictly separated from brand accent blue
    trace_max="#F59E0B",
    trace_avg="#34D399",
    trace_live="#F1F5F9",
    grid_line="#262C38",
    toggle_off_track="#3F4756",
    knob_off="#CBD5E1",
    knob_on="#FFFFFF",
    tband_fill_rgba=(248, 113, 113, 30),
    tv_fill_rgba=(255, 255, 255, 13),
    lmr_fill_rgba=(148, 163, 184, 16),
    caution_line_rgba=(248, 113, 113, 170),
    hud_bg_rgba=(30, 34, 42, 218),
    hud_border_rgba=(255, 255, 255, 28),
    overlay_safe_rgba=(52, 211, 153, 24),
    overlay_safe_border="#10B981",
    overlay_safe_text="#6EE7B7",
    overlay_ism_rgba=(148, 163, 184, 22),
    overlay_ism_border="#94A3B8",
    overlay_ism_text="#CBD5E1",
    overlay_broadcast_rgba=(148, 163, 184, 14),
    overlay_broadcast_border="#475569",
    overlay_broadcast_text="#9BA8BC",
    overlay_prohibited_rgba=(248, 113, 113, 26),
    overlay_prohibited_border="#DC2626",
    overlay_prohibited_text="#FCA5A5",
    overlay_lmr_rgba=(251, 191, 36, 20),
    overlay_lmr_border="#D97706",
    overlay_lmr_text="#FCD34D",
    overlay_tband_border="#FB7185",
    overlay_tband_text="#F87171",
    max_fill_rgba_top=(245, 158, 11, 68),
    max_fill_rgba_mid=(245, 158, 11, 20),
    max_fill_rgba_bot=(245, 158, 11, 0),
    cursor_crosshair="#7D8B9F",
    peak_dot_bg="#F87171",
    peak_dot_border="#FFFFFF",
    join_tick="#60A5FA",
    disabled_text="#6B778C",
    disabled_bg="#232833",
    info_bg="#1F293B",
)

LIGHT = ThemeTokens(
    bg_base="#FFFFFF",
    bg_panel="#F8FAFC",
    bg_raised="#F1F5F9",
    bg_input="#F1F5F9",
    bg_plot="#FFFFFF",
    divider="#CBD5E1",
    text_primary="#475569",
    text_secondary="#64748B",
    text_muted="#64748B",
    accent="#1D4ED8",
    accent_fill="#1D4ED8",
    accent_fill_hover="#1E40AF",
    accent_text="#1D4ED8",
    on_accent="#FFFFFF",
    success="#15803D",
    success_bg="#DCFCE7",
    warning="#B45309",
    warning_bg="#FEF3C7",
    danger="#B91C1C",
    danger_bg="#FEE2E2",
    trace_max="#D97706",
    trace_avg="#059669",
    trace_live="#64748B",
    grid_line="#E2E8F0",
    toggle_off_track="#CBD5E1",
    knob_off="#FFFFFF",
    knob_on="#FFFFFF",
    tband_fill_rgba=(220, 38, 38, 22),
    tv_fill_rgba=(71, 85, 105, 18),
    lmr_fill_rgba=(217, 119, 6, 18),
    caution_line_rgba=(220, 38, 38, 180),
    hud_bg_rgba=(255, 255, 255, 235),
    hud_border_rgba=(148, 163, 184, 120),
    overlay_safe_rgba=(16, 185, 129, 26),
    overlay_safe_border="#059669",
    overlay_safe_text="#047857",
    overlay_ism_rgba=(100, 116, 139, 20),
    overlay_ism_border="#64748B",
    overlay_ism_text="#475569",
    overlay_broadcast_rgba=(148, 163, 184, 18),
    overlay_broadcast_border="#94A3B8",
    overlay_broadcast_text="#475569",
    overlay_prohibited_rgba=(220, 38, 38, 22),
    overlay_prohibited_border="#DC2626",
    overlay_prohibited_text="#B91C1C",
    overlay_lmr_rgba=(217, 119, 6, 20),
    overlay_lmr_border="#D97706",
    overlay_lmr_text="#B45309",
    overlay_tband_border="#DC2626",
    overlay_tband_text="#B91C1C",
    max_fill_rgba_top=(217, 119, 6, 48),
    max_fill_rgba_mid=(217, 119, 6, 16),
    max_fill_rgba_bot=(217, 119, 6, 0),
    cursor_crosshair="#64748B",
    peak_dot_bg="#DC2626",
    peak_dot_border="#FFFFFF",
    join_tick="#1D4ED8",
    disabled_text="#94A3B8",
    disabled_bg="#E2E8F0",
    info_bg="#EFF6FF",
)


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance for a `#RRGGBB` color string."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two `#RRGGBB` colors."""
    l1 = relative_luminance(fg_hex)
    l2 = relative_luminance(bg_hex)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)

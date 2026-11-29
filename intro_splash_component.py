"""
PaddyGuard AI - Cinematic Non-AI Agrarian Opening Animation Component
====================================================================
Text:
  Top:    "Agriculture is survival"
  Middle: "for"
  Bottom: "better future"

Color Grading:
  - Kodachrome 5207 Warm Tone Curve
  - Rich Loamy Peat Earth (#0b110d)
  - Unbleached Natural Bone Linen (#f4efe6)
  - Raw Terracotta Ochre (#cca174)
  - Golden Hour Harvest Sunlight (#e5b869)
  - Micro-Film Grain & Analog Halation (Zero AI neon/plastic)
"""

import streamlit as st

def render_cinematic_opening_splash(auto_dismiss_seconds: float = 4.0):
    """
    Renders an authentic, non-AI filmic opening animation on website launch.
    Automatically dissolves smoothly after `auto_dismiss_seconds` to reveal the website,
    with an instant 'Skip / Enter' button.
    """
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;1,400&display=swap');

    /* Fullscreen Opening Overlay */
    .paddy-splash-overlay {{
        position: fixed;
        inset: 0;
        z-index: 999999;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        background: radial-gradient(circle at 50% 45%, #182014 0%, #0d130a 50%, #060905 100%);
        box-shadow: inset 0 0 160px rgba(0, 0, 0, 0.9);
        animation: splashFadeOut 0.9s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        animation-delay: {auto_dismiss_seconds}s;
        pointer-events: auto;
        font-family: 'Playfair Display', Georgia, serif;
        overflow: hidden;
    }}

    @keyframes splashFadeOut {{
        0% {{ opacity: 1; visibility: visible; transform: scale(1); }}
        99% {{ opacity: 0; visibility: visible; transform: scale(1.02); }}
        100% {{ opacity: 0; visibility: hidden; pointer-events: none; display: none; }}
    }}

    /* Analog Grain Overlay (SVG noise) */
    .paddy-grain-layer {{
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        opacity: 0.045;
        pointer-events: none;
        background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noiseFilter'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noiseFilter)'/%3E%3C/svg%3E");
    }}

    /* Organic Dawn Light Beam */
    .paddy-dawn-ray {{
        position: absolute;
        top: -20%;
        left: -20%;
        width: 140%;
        height: 140%;
        background: radial-gradient(circle at 50% 40%, rgba(229, 184, 105, 0.12) 0%, transparent 60%);
        pointer-events: none;
        animation: dawnPulse 5s ease-in-out infinite alternate;
    }}

    @keyframes dawnPulse {{
        0% {{ opacity: 0.7; transform: scale(0.98); }}
        100% {{ opacity: 1.0; transform: scale(1.03); }}
    }}

    /* Staggered Text Animations */
    .paddy-text-top {{
        opacity: 0;
        font-size: clamp(2rem, 5vw, 4.2rem);
        font-weight: 400;
        color: #f4efe6;
        letter-spacing: 0.06em;
        line-height: 1.1;
        text-align: center;
        text-shadow: 0 0 30px rgba(244, 239, 230, 0.25);
        animation: textRise 1.3s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        animation-delay: 0.3s;
    }}

    .paddy-text-mid {{
        opacity: 0;
        font-size: clamp(1.4rem, 3.2vw, 2.5rem);
        font-style: italic;
        font-weight: 400;
        color: #cca174;
        letter-spacing: 0.18em;
        margin: 0.6rem 0;
        position: relative;
        animation: textBloom 1.2s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        animation-delay: 0.9s;
    }}
    .paddy-text-mid::before, .paddy-text-mid::after {{
        content: '';
        display: inline-block;
        width: 32px;
        height: 1px;
        background: rgba(204, 161, 116, 0.35);
        vertical-align: middle;
        margin: 0 16px;
    }}

    .paddy-text-bot {{
        opacity: 0;
        font-size: clamp(2.4rem, 6.2vw, 5.4rem);
        font-weight: 600;
        color: #e5b869;
        letter-spacing: 0.05em;
        line-height: 1.1;
        text-align: center;
        text-shadow: 0 0 35px rgba(229, 184, 105, 0.35), 0 0 70px rgba(184, 134, 58, 0.18);
        animation: textRise 1.5s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        animation-delay: 1.4s;
    }}

    .paddy-skip-hint {{
        opacity: 0;
        margin-top: 2.2rem;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        font-size: 0.72rem;
        letter-spacing: 0.24em;
        text-transform: uppercase;
        color: #8c9886;
        animation: textRise 1.0s ease forwards;
        animation-delay: 2.0s;
        cursor: pointer;
        padding: 6px 18px;
        border: 1px solid rgba(212, 163, 89, 0.25);
        border-radius: 999px;
        background: rgba(18, 24, 16, 0.6);
        transition: all 0.3s ease;
    }}
    .paddy-skip-hint:hover {{
        background: rgba(212, 163, 89, 0.15);
        color: #f4efe6;
        border-color: rgba(212, 163, 89, 0.5);
    }}

    @keyframes textRise {{
        0% {{ opacity: 0; transform: translateY(22px); filter: blur(6px); }}
        100% {{ opacity: 1; transform: translateY(0); filter: blur(0); }}
    }}

    @keyframes textBloom {{
        0% {{ opacity: 0; transform: translateY(14px) scale(0.92); filter: blur(4px); }}
        100% {{ opacity: 0.95; transform: translateY(0) scale(1); filter: blur(0); }}
    }}
    </style>

    <div class="paddy-splash-overlay" id="paddySplashOverlay" onclick="this.style.display='none';">
        <div class="paddy-grain-layer"></div>
        <div class="paddy-dawn-ray"></div>
        
        <div style="position: relative; z-index: 10; display: flex; flex-direction: column; align-items: center; padding: 0 1.5rem;">
            <div class="paddy-text-top">Agriculture is survival</div>
            <div class="paddy-text-mid">for</div>
            <div class="paddy-text-bot">better future</div>
            <div class="paddy-skip-hint" onclick="document.getElementById('paddySplashOverlay').style.display='none';">
                Entering PaddyGuard • Tap to skip
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_cinematic_hero_banner():
    """
    Renders an elegant, non-AI filmic banner at the top of the page.
    Permanent hero banner format (doesn't disappear).
    """
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;1,400&display=swap');

    .paddy-hero-card {
        position: relative;
        width: 100%;
        margin: 0.5rem 0 1.6rem 0;
        padding: 3rem 1.5rem 2.8rem 1.5rem;
        border-radius: 18px;
        background: radial-gradient(circle at 50% 35%, #182215 0%, #0d140b 55%, #070a06 100%);
        border: 1px solid rgba(212, 163, 89, 0.22);
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.55), inset 0 0 100px rgba(0, 0, 0, 0.7);
        text-align: center;
        overflow: hidden;
        font-family: 'Playfair Display', Georgia, serif;
    }

    .paddy-hero-grain {
        position: absolute;
        inset: 0;
        opacity: 0.04;
        pointer-events: none;
        background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noiseFilter'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.8' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noiseFilter)'/%3E%3C/svg%3E");
    }

    .paddy-hero-top {
        font-size: clamp(1.6rem, 3.8vw, 2.8rem);
        color: #f4efe6;
        font-weight: 400;
        letter-spacing: 0.05em;
        line-height: 1.15;
        text-shadow: 0 0 24px rgba(244, 239, 230, 0.2);
    }

    .paddy-hero-mid {
        font-size: clamp(1.2rem, 2.4vw, 1.8rem);
        font-style: italic;
        color: #cca174;
        margin: 0.4rem 0;
        letter-spacing: 0.16em;
    }

    .paddy-hero-bot {
        font-size: clamp(2.0rem, 4.8vw, 3.6rem);
        color: #e5b869;
        font-weight: 600;
        letter-spacing: 0.04em;
        line-height: 1.1;
        text-shadow: 0 0 30px rgba(229, 184, 105, 0.3);
    }

    .paddy-hero-sub {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        font-size: 0.8rem;
        color: #8f9d8a;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-top: 1.2rem;
    }
    </style>

    <div class="paddy-hero-card">
        <div class="paddy-hero-grain"></div>
        <div class="paddy-hero-top">Agriculture is survival</div>
        <div class="paddy-hero-mid">• for •</div>
        <div class="paddy-hero-bot">better future</div>
        <div class="paddy-hero-sub">🌾 Kisan Smart Crop Diagnostics & Triage Advisory</div>
    </div>
    """, unsafe_allow_html=True)

"""The isometric support office drawn as one SVG: three workstations on a shared floor.

Read screenshot (left), Find guide (middle) and IT (right). Each station has a desk,
a monitor, a chair and a person. A station's state comes from support_office:

- idle / done: the person sits turned towards the room (face visible); done adds a check mark.
- active: the person turns to the monitor and types; the screen glows.

scene_svg(states, labels, animated=True) draws the turn and the typing with CSS
animations inside the SVG. animated=False draws the same state without any motion
(the person already at the keyboard), for users who prefer reduced motion.

The SVG is shown as an <img> (data URI), because st.html removes inline SVG.
Text inside it is decoration only; support_office.py writes every state as HTML text too.
"""

import base64
import html
import math

DESKS = ("screenshot", "guide", "it")
U = 17.0  # one floor unit in pixels
ORIGIN = (200.0, 66.0)
LEFT, WIDTH, HEIGHT = 20, 360, 236  # the empty sides and front tip of the floor are cut off
STATIONS = {"screenshot": (2.6, 9.4), "guide": (6.0, 6.0), "it": (9.4, 2.6)}  # desk centres on the floor
COS, SIN = math.cos(math.radians(30)), 0.5

NAVY, NAVY_2, NAVY_3 = "#0B2545", "#13315C", "#1D4E89"
TEAL, TEAL_LIGHT = "#0C6E6E", "#2DD4BF"
SKIN, HAIR = "#E9C4A6", "#3B2A20"
SHIRTS = {"screenshot": "#5B7FA6", "guide": TEAL, "it": "#8E6BBF"}

# Each animated element is a wrapper <g> with no transform attribute (a CSS transform would replace it)
# and a pivot in user-space pixels (style="transform-origin:..."), so turning, typing and nodding stay in place.
ANIMATION_CSS = """
.act .idle{animation:rb-out .3s ease-in forwards;}
.act .work{transform:scaleX(0);animation:rb-in .3s ease-out .3s forwards;}
.act .tap-l{animation:rb-tap .3s ease-in-out .6s infinite alternate;}
.act .tap-r{animation:rb-tap .3s ease-in-out .75s infinite alternate;}
.act .nod{animation:rb-nod 1.8s ease-in-out .6s infinite;}
.act .screen{animation:rb-glow 1.4s ease-in-out .3s infinite;}
.act .ping{animation:rb-ping 1.6s ease-out infinite;}
@keyframes rb-out{to{transform:scaleX(0);}}
@keyframes rb-in{from{transform:scaleX(0);}to{transform:scaleX(1);}}
@keyframes rb-tap{from{transform:translateY(0);}to{transform:translateY(-2.5px);}}
@keyframes rb-nod{0%,100%{transform:rotate(0);}50%{transform:rotate(-4deg);}}
@keyframes rb-glow{0%,100%{fill:#1C7F78;}50%{fill:#2DD4BF;}}
@keyframes rb-ping{0%{opacity:.9;transform:scale(.6);}100%{opacity:0;transform:scale(1.8);}}
"""


def iso(x: float, y: float, z: float = 0.0) -> tuple[float, float]:
    return ORIGIN[0] + (x - y) * U * COS, ORIGIN[1] + (x + y) * U * SIN - z * U


def _points(*corners) -> str:
    return " ".join(f"{px:.1f},{py:.1f}" for px, py in (iso(*c) for c in corners))


def poly(corners, fill: str, extra: str = "") -> str:
    return f'<polygon points="{_points(*corners)}" fill="{fill}"{extra}/>'


def box(x, y, z, w, d, h, top, front, side, cls: str = "") -> str:
    """A box seen from the front: top, the +y face (front) and the +x face (side)."""
    extra = f' class="{cls}"' if cls else ""
    return (poly([(x, y, z + h), (x + w, y, z + h), (x + w, y + d, z + h), (x, y + d, z + h)], top, extra)
            + poly([(x, y + d, z), (x + w, y + d, z), (x + w, y + d, z + h), (x, y + d, z + h)], front, extra)
            + poly([(x + w, y, z), (x + w, y + d, z), (x + w, y + d, z + h), (x + w, y, z + h)], side, extra))


def _room() -> str:
    parts = [poly([(0, 0, 0), (12, 0, 0), (12, 12, 0), (0, 12, 0)], "#DCE6F0")]
    for i in range(1, 12, 2):  # floor tiles
        parts.append(f'<polyline points="{_points((i, 0, 0), (i, 12, 0))}" stroke="#CBD8E6" stroke-width="1" fill="none"/>')
        parts.append(f'<polyline points="{_points((0, i, 0), (12, i, 0))}" stroke="#CBD8E6" stroke-width="1" fill="none"/>')
    height = 3.4
    parts.append(poly([(0, 0, 0), (0, 12, 0), (0, 12, height), (0, 0, height)], NAVY_2))     # left wall
    parts.append(poly([(0, 0, 0), (12, 0, 0), (12, 0, height), (0, 0, height)], "#1A3B66"))  # back wall
    parts.append(poly([(4.5, 0, 1.4), (8.5, 0, 1.4), (8.5, 0, 2.9), (4.5, 0, 2.9)], "#7FB8D6"))  # window
    parts.append(poly([(6.5, 0, 1.4), (6.6, 0, 1.4), (6.6, 0, 2.9), (6.5, 0, 2.9)], "#1A3B66"))
    parts.append(poly([(0, 3.2, 2.0), (0, 8.2, 2.0), (0, 8.2, 2.8), (0, 3.2, 2.8)], TEAL))     # sign
    sx, sy = iso(0, 5.7, 2.4)
    # the left wall faces +x: text runs towards -y (up and to the right on screen)
    parts.append(f'<text x="0" y="3" font-family="Segoe UI, Arial, sans-serif" font-size="9" font-weight="700" '
                 f'fill="#FFFFFF" text-anchor="middle" transform="matrix({COS:.3f} -0.5 0 1 {sx:.1f} {sy:.1f})">'
                 f'RHEINBRIDGE IT</text>')
    parts.append(box(10.6, 0.4, 0, 0.9, 0.9, 0.8, "#3E7C5A", "#2F6347", "#264F39"))           # plant pot
    px, py = iso(11.05, 0.85, 0.8)
    parts.append(f'<circle cx="{px:.1f}" cy="{py - 9:.1f}" r="11" fill="#3FA06B"/>'
                 f'<circle cx="{px + 7:.1f}" cy="{py - 15:.1f}" r="7" fill="#4DB87C"/>')
    return "".join(parts)


def _item(desk: str, cx: float, cy: float) -> str:
    z = 1.0
    if desk == "screenshot":  # a printed screenshot with a blue title bar
        return (poly([(cx + 0.55, cy - 0.35, z + 0.01), (cx + 1.1, cy - 0.35, z + 0.01),
                      (cx + 1.1, cy + 0.25, z + 0.01), (cx + 0.55, cy + 0.25, z + 0.01)], "#F1F5F9")
                + poly([(cx + 0.55, cy - 0.35, z + 0.02), (cx + 1.1, cy - 0.35, z + 0.02),
                        (cx + 1.1, cy - 0.2, z + 0.02), (cx + 0.55, cy - 0.2, z + 0.02)], NAVY_3))
    if desk == "guide":  # a stack of guides
        return (box(cx + 0.55, cy - 0.35, z, 0.5, 0.6, 0.12, "#E2E8F0", TEAL, "#0A5757")
                + box(cx + 0.58, cy - 0.32, z + 0.12, 0.45, 0.55, 0.12, "#E2E8F0", NAVY_3, "#173F6E"))
    return (box(cx + 0.55, cy - 0.35, z, 0.55, 0.6, 0.1, "#9FB6CC", "#7F97B0", "#6A8299")  # IT: ticket tray
            + poly([(cx + 0.62, cy - 0.25, z + 0.11), (cx + 1.0, cy - 0.25, z + 0.11),
                    (cx + 1.0, cy + 0.15, z + 0.11), (cx + 0.62, cy + 0.15, z + 0.11)], "#FDE68A"))


def _origin(x: float, y: float) -> str:
    return f' style="transform-origin:{x:.1f}px {y:.1f}px"'


def _person(desk: str, sx: float, sy: float, state: str, animated: bool) -> str:
    """A seated person at screen point (sx, sy) = top of the seat. Facing the room (idle pose)
    or turned to the monitor, up and to the right, typing (work pose)."""
    shirt = SHIRTS[desk]
    pivot = _origin(sx, sy)  # the turn: squeeze to a line above the seat, then open the other pose
    idle = (f'<g class="pose idle"{pivot}><rect x="{sx - 7:.1f}" y="{sy - 19:.1f}" width="14" height="19" rx="5" fill="{shirt}"/>'
            f'<rect x="{sx - 10:.1f}" y="{sy - 16:.1f}" width="4" height="12" rx="2" fill="{shirt}"/>'
            f'<rect x="{sx + 6:.1f}" y="{sy - 16:.1f}" width="4" height="12" rx="2" fill="{shirt}"/>'
            f'<circle cx="{sx:.1f}" cy="{sy - 26:.1f}" r="6.5" fill="{SKIN}"/>'
            f'<path d="M{sx - 6.5:.1f} {sy - 27:.1f}a6.5 6.5 0 0 1 13 0z" fill="{HAIR}"/>'
            f'<circle cx="{sx - 2.3:.1f}" cy="{sy - 25:.1f}" r=".9" fill="{NAVY}"/>'
            f'<circle cx="{sx + 2.3:.1f}" cy="{sy - 25:.1f}" r=".9" fill="{NAVY}"/></g>')
    work = (f'<g class="pose work"{pivot}><rect x="{sx - 7:.1f}" y="{sy - 19:.1f}" width="14" height="19" rx="5" '
            f'fill="{shirt}"/>'
            f'<g class="tap-l"><rect x="{sx - 4:.1f}" y="{sy - 21:.1f}" width="4" height="11" rx="2" fill="{shirt}" '
            f'transform="rotate(48 {sx - 2:.1f} {sy - 15:.1f})"/></g>'
            f'<g class="tap-r"><rect x="{sx + 3:.1f}" y="{sy - 20:.1f}" width="4" height="11" rx="2" fill="{shirt}" '
            f'transform="rotate(48 {sx + 5:.1f} {sy - 14:.1f})"/></g>'
            f'<g class="nod"{_origin(sx + 1, sy - 20)}><circle cx="{sx + 1:.1f}" cy="{sy - 26:.1f}" r="6.5" '
            f'fill="{HAIR}"/><circle cx="{sx + 5.5:.1f}" cy="{sy - 25:.1f}" r="1.6" fill="{SKIN}"/></g></g>')
    if state != "active":
        return idle
    return work if not animated else idle + work


def _station(desk: str, state: str, label: str, animated: bool) -> str:
    cx, cy = STATIONS[desk]
    active = state == "active"
    screen = TEAL_LIGHT if active and not animated else ("#1C7F78" if state == "done" else "#173F6E")
    parts = [f'<g class="station {"act" if active else state}" data-desk="{desk}">']
    parts.append(box(cx - 0.45, cy + 0.85, 0, 0.9, 0.9, 0.55, "#4A6382", "#3D5A80", "#324B6B"))   # chair seat
    parts.append(box(cx - 1.25, cy - 0.65, 0, 2.5, 1.3, 1.0, "#C9D6E3", "#9FB6CC", "#8AA3BC"))   # desk
    parts.append(box(cx - 0.12, cy - 0.5, 1.0, 0.24, 0.2, 0.25, "#9FB6CC", "#8AA3BC", "#7F97B0"))  # stand
    parts.append(box(cx - 0.7, cy - 0.62, 1.25, 1.4, 0.12, 0.85, "#5B7FA6", "#2A4A73", "#223D5F"))  # monitor
    parts.append(poly([(cx - 0.6, cy - 0.5, 1.33), (cx + 0.6, cy - 0.5, 1.33),
                       (cx + 0.6, cy - 0.5, 2.02), (cx - 0.6, cy - 0.5, 2.02)], screen, ' class="screen"'))
    if active or state == "done":
        for row, width in ((1.85, 0.8), (1.7, 0.6), (1.55, 0.9)):  # text lines on the screen
            parts.append(poly([(cx - 0.5, cy - 0.49, row), (cx - 0.5 + width, cy - 0.49, row),
                               (cx - 0.5 + width, cy - 0.49, row + 0.05), (cx - 0.5, cy - 0.49, row + 0.05)],
                              "#E6FFFA"))
    parts.append(box(cx - 0.5, cy + 0.0, 1.0, 1.0, 0.35, 0.04, "#E2E8F0", "#9FB6CC", "#8AA3BC"))    # keyboard
    parts.append(_item(desk, cx, cy))
    parts.append(box(cx - 0.45, cy + 0.75, 0.55, 0.9, 0.12, 0.45, "#4A6382", "#3D5A80", "#324B6B"))  # backrest
    sx, sy = iso(cx, cy + 1.3, 0.55)
    parts.append(_person(desk, sx, sy, state, animated))
    if active:
        px, py = iso(cx + 0.2, cy - 0.6, 2.6)
        if animated:
            parts.append(f'<g class="ping"{_origin(px, py)}><circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="none" '
                         f'stroke="{TEAL_LIGHT}" stroke-width="2"/></g>')
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{TEAL_LIGHT}"/>')
    elif state == "done":
        px, py = iso(cx + 0.2, cy - 0.6, 2.6)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="#99F6E4"/>'
                     f'<path d="M{px - 3.3:.1f} {py:.1f}l2.3 2.4 4.4-4.6" stroke="{NAVY}" stroke-width="1.8" '
                     f'fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
    lx, ly = iso(cx + 0.9, cy + 2.6, 0)
    width = 7 + 5.6 * len(label)
    parts.append(f'<rect x="{lx - width / 2:.1f}" y="{ly - 9:.1f}" width="{width:.1f}" height="15" rx="7.5" '
                 f'fill="{TEAL if active else NAVY}"/>'
                 f'<text x="{lx:.1f}" y="{ly + 2:.1f}" font-family="Segoe UI, Arial, sans-serif" font-size="10" '
                 f'font-weight="700" fill="#FFFFFF" text-anchor="middle">{html.escape(label)}</text>')
    parts.append("</g>")
    return "".join(parts)


def scene_svg(states: dict, labels: dict, animated: bool = True) -> str:
    """The whole office. states and labels map each desk to its state and its short name."""
    style = f"<style>{ANIMATION_CSS}</style>" if animated else ""
    order = sorted(DESKS, key=lambda desk: sum(STATIONS[desk]) - STATIONS[desk][0] * 1e-3)  # back to front
    stations = "".join(_station(desk, states.get(desk, "idle"), labels[desk], animated) for desk in order)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{LEFT} 0 {WIDTH} {HEIGHT}" width="{WIDTH}" '
            f'height="{HEIGHT}">{style}{_room()}{stations}</svg>')


def data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")

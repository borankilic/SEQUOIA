from PySide6.QtGui import QColor


def wavelength_color(wavelength_m: float) -> QColor:
    """Approximate display colour of a wavelength; UV and IR fade to violet and dark red."""
    nm = wavelength_m * 1e9
    if nm < 380:
        r, g, b, f = 0.5, 0.2, 0.8, 1.0
    elif nm < 440:
        r, g, b, f = (440 - nm) / 60, 0.0, 1.0, 0.3 + 0.7 * (nm - 380) / 60
    elif nm < 490:
        r, g, b, f = 0.0, (nm - 440) / 50, 1.0, 1.0
    elif nm < 510:
        r, g, b, f = 0.0, 1.0, (510 - nm) / 20, 1.0
    elif nm < 580:
        r, g, b, f = (nm - 510) / 70, 1.0, 0.0, 1.0
    elif nm < 645:
        r, g, b, f = 1.0, (645 - nm) / 65, 0.0, 1.0
    elif nm <= 780:
        r, g, b, f = 1.0, 0.0, 0.0, 0.3 + 0.7 * (780 - nm) / 135
    else:
        r, g, b, f = 0.55, 0.0, 0.0, 1.0
    # darken so that yellow-green stays visible on a light canvas
    return QColor.fromRgbF(r * f * 0.85, g * f * 0.75, b * f * 0.9)


def _luminance(c: QColor) -> float:
    def lin(v: float) -> float:
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(c.redF()) + 0.7152 * lin(c.greenF()) + 0.0722 * lin(c.blueF())


def contrast(a: QColor, b: QColor) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)))
    return (lb + 0.05) / (la + 0.05)


def readable_on(color: QColor, background: QColor, ratio: float = 3.0) -> QColor:
    h, sat, light, _a = color.getHslF()
    h = max(h, 0.0)
    step = 0.02 if _luminance(background) < 0.18 else -0.02
    out = QColor(color)
    while contrast(out, background) < ratio and 0.0 < light < 1.0:
        light = min(1.0, max(0.0, light + step))
        out = QColor.fromHslF(h, sat, light)
    return out

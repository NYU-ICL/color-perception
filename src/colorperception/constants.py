"""Display, setup, and color-gamut constants used throughout the package.

All luminance values are in nits (cd/m^2).
"""

import numpy as np
from colour.models import (
    RGB_COLOURSPACE_BT2020,
    RGB_COLOURSPACE_DISPLAY_P3,
    RGB_Colourspace,
    RGB_COLOURSPACE_sRGB,
)

EPSILON = 1e-6  # small constant to avoid division by zero

# Reference display (EIZO CG3145 in the direct-view study, EIZO CG3146 in the OST-AR studies;
# both models share the same specifications, including the primaries below)
EIZO_PEAK_LUMINANCE = 1000.0
EIZO_BLACK_LEVEL = 0.001

# OST-AR beam splitters (Sec. 4): fraction of display light reflected toward the observer and
# of background light transmitted through the splitter
BEAM_SPLITTER_REFLECTANCE = 0.8
BEAM_SPLITTER_TRANSMITTANCE = 0.2

# EIZO native gamut (Fig. 4) with a D65 white point. The manufacturer's datasheet lists
# slightly different primaries: R (0.68652, 0.31054), G (0.22070, 0.72460), B (0.15038, 0.04588).
RGB_COLOURSPACE_EIZO = RGB_Colourspace(
    name="EIZO CG3145/CG3146",
    primaries=np.array([[0.6864, 0.3110], [0.2201, 0.7245], [0.1517, 0.0559]], dtype=np.float64),
    whitepoint=np.array([0.3127, 0.3290], dtype=np.float64),
    whitepoint_name="D65",
    use_derived_matrix_RGB_to_XYZ=True,
    use_derived_matrix_XYZ_to_RGB=True,
)

# Color gamuts studied in the paper, keyed by short identifiers. "BT709" uses colour-science's
# sRGB colourspace, which shares the BT.709 primaries and white point (its RGB<->XYZ matrices are
# the rounded IEC 61966-2-1 ones, within 4e-5 of the BT.709-derived matrices).
GAMUTS: dict[str, RGB_Colourspace] = {
    "BT2020": RGB_COLOURSPACE_BT2020,
    "EIZO": RGB_COLOURSPACE_EIZO,
    "P3": RGB_COLOURSPACE_DISPLAY_P3,
    "BT709": RGB_COLOURSPACE_sRGB,
}

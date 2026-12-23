"""RGB frame layout shared by the physics server and the native window."""

W, H = 896, 560
EW, EH = 448, 280
EYE_OFFSET = 8 + W * H * 3
FRAME_BYTES = EYE_OFFSET + EW * EH * 3

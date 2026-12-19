"""Shared empty studio reference for development runs."""
import numpy as np


def navy_plate(p):
    """A smooth, empty navy studio reference, no object pixels or model calls."""
    h,w = p.shape
    y,x = np.ogrid[:h,:w]
    x = x/(w-1)
    horizon = int(np.nonzero(p)[0].max()*0.84)
    yy = (y-horizon)/h
    glow = np.exp(-((x-0.81)/0.49)**2 - ((yy+0.08)/0.56)**2)
    deck = 0.5+0.5*np.tanh(yy/0.012)
    brightness = glow + deck*0.32*np.exp(-np.maximum(yy,0)/0.20)
    rgb = np.array([9.,16.,33.]) + brightness[...,None]*[32.,48.,72.]
    return np.rint(rgb).astype(np.uint8)

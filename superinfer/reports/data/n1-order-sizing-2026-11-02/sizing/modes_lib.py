"""Order classes shared by modes.py and paired.py."""
def mode(r):
    h0, h1 = r['hum']; p0, p1 = r['prenorm'][0]; t1 = r['topk'][1]
    if h1 - h0 >= 14: return 'normal: prenorm beside Humming'
    if p1 <= h0 + 8 and t1 > h1: return 'A: prenorm, Humming, then top-k'
    if p1 > h1: return 'B: prenorm after Humming'
    return 'other'

import numpy as np

def logits(p):
    q = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(q) - np.log1p(-q)

def combinar(a, b, cfg):
    za, zb = logits(a), logits(b)
    wa, wb = cfg["pesos"][:2]
    eta = wa * za + wb * zb + cfg["intercepto"]
    if cfg["esquema"] == "indicador":
        eta += cfg["pesos"][2] * ((a > 0.0421) & (a < 0.6145))
    conjunto = 1 / (1 + np.exp(-np.clip(eta, -100, 100)))
    if cfg["esquema"] == "cascada":
        conjunto = np.where(np.abs(za) >= cfg["limite_logit"], a, conjunto)
    return conjunto

def decisiones(a, b, cfg):
    p = combinar(a, b, cfg)
    voto = p >= cfg["umbral"]
    coinciden = ((a >= 0.5) == (b >= 0.5)) & ((a >= 0.5) == voto)
    duda = (~coinciden) | (np.abs(p - cfg["umbral"]) <= cfg["margen"])
    return p, voto, coinciden, duda

def politica_principal(a, b, cfg, consenso=False):
    gris = (a > cfg["umbral_real_a"]) & (a < cfg["umbral_ia_a"])
    media = (a + b) / 2
    voto_a = a >= cfg["voto_a"]
    voto_b = b >= cfg["voto_b"]
    orientacion_gris = voto_a if consenso else (media >= cfg["umbral_promedio"])
    ia = (a >= cfg["umbral_ia_a"]) | (gris & orientacion_gris)
    emitir = ~np.asarray(gris & (voto_a != voto_b)) if consenso else np.ones_like(gris, dtype=bool)
    return np.where(gris, media, a), ia, emitir, gris

def anterior(a, b):
    gris = (a > 0.0421) & (a < 0.6145)
    media = (a + b) / 2
    return np.where(gris, media, a), (a >= 0.6145) | (gris & (media >= 0.155))

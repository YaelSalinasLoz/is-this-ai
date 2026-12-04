import io
import json
import warnings
import numpy as np
from PIL import Image, ImageFile, ImageOps, PngImagePlugin, UnidentifiedImageError

import preprocesamiento as a
import preprocesamiento_b as b
from ensamble import politica_principal
from pyodide.ffi import to_js
import jpeg_pamela

ImageFile.LOAD_TRUNCATED_IMAGES = False
PngImagePlugin.MAX_TEXT_CHUNK = 1024**2
PngImagePlugin.MAX_TEXT_MEMORY = 64 * 1024**2
with open("config_principal.json") as archivo:
    config = json.load(archivo)


def comprimir_jpeg(im, calidad):
    pixeles = jpeg_pamela.recomprimir(to_js(im.tobytes()), *im.size, calidad)
    return Image.frombytes("RGB", im.size, bytes(pixeles.to_py()))


# Pillow de Pyodide incluye IJG 9. El entrenamiento utilizó libjpeg-turbo 3.1.1.
a.comprimir_jpeg = b.comprimir_jpeg = comprimir_jpeg


def abrir_foto():
    with open("entrada", "rb") as f:
        data = f.read()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as im:
                w, h = im.size
                if min(w, h) < 32 or w*h > 24_000_000 or max(w, h) > 12000 or max(w, h)/min(w, h) > 40:
                    return "Choose a photo between 32 and 12,000 pixels per side, up to 24 megapixels and no wider or taller than a 40:1 ratio."
                if getattr(im, "n_frames", 1) != 1:
                    return "Choose a still image."
                if im.format == "PNG" and not data.endswith(bytes.fromhex("0000000049454e44ae426082")):
                    return "This PNG file is incomplete."
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                global imagen
                im.load()
                if im.format == "JPEG":
                    canales = 4 if im.mode == "CMYK" else 3
                    pixeles = jpeg_pamela.decodificar(to_js(data), *im.size, canales)
                    decodificada = Image.frombytes("CMYK" if canales == 4 else "RGB", im.size, bytes(pixeles.to_py()))
                    decodificada.info.update(im.info)
                    imagen = ImageOps.exif_transpose(decodificada).convert("RGB")
                else:
                    imagen = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombWarning, Image.DecompressionBombError):
        return "Choose a valid JPG, PNG, or WebP photo."
    return ""


def preparar(nombre):
    rgb, fft = a.vistas_inferencia(imagen) if nombre == "a" else b.vistas_inferencia(b.base(imagen))
    return rgb.ravel(), fft.ravel()


def combinar_vistas(probabilidades):
    p = np.clip(np.asarray(probabilidades.to_py(), dtype=float), 1e-7, 1-1e-7)
    return float(1/(1+np.exp(-np.mean(np.log(p/(1-p)))/1.1)))


def resultado(pa, pb):
    p, ia, _, duda = politica_principal(pa, pb, config)
    return json.dumps({
        "veredicto": "Likely AI-generated" if ia else "Likely real",
        "lowConfidence": bool(duda),
        "puntaje": round(100*float(p), 2)
    })

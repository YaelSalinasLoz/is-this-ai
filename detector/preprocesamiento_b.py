import io
import random
import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageEnhance

IMG_SIZE = 224
LADO_MAXIMO = 768
CALIDAD_BASE = 92
MEDIA_IMAGENET = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD_IMAGENET = np.array([0.229, 0.224, 0.225], dtype=np.float32)
VENTANA_HANN_2D = np.outer(np.hanning(IMG_SIZE), np.hanning(IMG_SIZE)).astype(np.float32)
REMUESTREOS = [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]


def comprimir_jpeg(img, calidad):
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=int(calidad))
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def base(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > LADO_MAXIMO:
        img.thumbnail((LADO_MAXIMO, LADO_MAXIMO), Image.Resampling.LANCZOS)
    if min(img.size) < IMG_SIZE:
        f = IMG_SIZE / min(img.size)
        img = img.resize((max(IMG_SIZE, round(img.width * f)), max(IMG_SIZE, round(img.height * f))), Image.Resampling.LANCZOS)
    return img


def aumentar(img, cfg):
    """Mismas transformaciones aleatorias para fotos reales y generadas."""
    if random.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.4:
        for mejora in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            img = mejora(img).enhance(random.uniform(0.75, 1.25))
    if random.random() < cfg.prob_reescalado:
        f = random.uniform(max(0.5, IMG_SIZE / min(img.size)), 1.0)
        chico = (max(IMG_SIZE, round(img.width * f)), max(IMG_SIZE, round(img.height * f)))
        img = img.resize(chico, random.choice(REMUESTREOS))
    if random.random() < cfg.prob_desenfoque:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 1.0)))
    return img


def cuadrado(img, pos=0.5, escala=1.0):
    lado = max(1, int(min(img.size) * escala))
    sobra_x, sobra_y = img.width - lado, img.height - lado
    if img.width >= img.height:
        x, y = int(sobra_x * pos), sobra_y // 2
    else:
        x, y = sobra_x // 2, int(sobra_y * pos)
    return img.crop((x, y, x + lado, y + lado))


def tensor_rgb(recorte):
    arr = np.asarray(recorte.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return np.transpose((arr - MEDIA_IMAGENET) / STD_IMAGENET, (2, 0, 1)).astype(np.float32)


def tensor_fft(img, fx=0.5, fy=0.5):
    x, y = int((img.width - IMG_SIZE) * fx), int((img.height - IMG_SIZE) * fy)
    gris = np.asarray(img.crop((x, y, x + IMG_SIZE, y + IMG_SIZE)).convert("L"), dtype=np.float32) / 255.0
    espectro = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((gris - gris.mean()) * VENTANA_HANN_2D)))).astype(np.float32)
    return ((espectro - espectro.mean()) / (espectro.std() + 1e-6))[np.newaxis].astype(np.float32)


def par_entrenamiento(img, cfg):
    img = aumentar(base(img), cfg)
    calidad = random.randint(cfg.jpeg_calidad_min, cfg.jpeg_calidad_max) if random.random() < cfg.prob_jpeg else CALIDAD_BASE
    img = comprimir_jpeg(img, calidad)
    rgb = tensor_rgb(cuadrado(img, pos=random.random(), escala=random.uniform(0.75, 1.0)))
    return rgb, tensor_fft(img, random.random(), random.random())


def par_evaluacion(img):
    img = comprimir_jpeg(base(img), CALIDAD_BASE)
    return tensor_rgb(cuadrado(img)), tensor_fft(img)


def vistas_inferencia(img):
    """5 vistas deterministas: la primera es la central."""
    img = comprimir_jpeg(base(img), CALIDAD_BASE)
    plan = [((0.5, 1.0), (0.5, 0.5)), ((0.0, 1.0), (0.25, 0.25)), ((1.0, 1.0), (0.75, 0.25)),
            ((0.5, 0.85), (0.25, 0.75)), ((0.5, 0.75), (0.75, 0.75))]
    rgb = np.stack([tensor_rgb(cuadrado(img, p, e)) for (p, e), _ in plan])
    fft = np.stack([tensor_fft(img, fx, fy) for _, (fx, fy) in plan])
    return rgb, fft

import io
import random
import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageEnhance, PngImagePlugin, ImageFile

PngImagePlugin.MAX_TEXT_CHUNK = 100 * (1024 ** 2)
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_SIZE = 224
LADO_MAXIMO = 768
LADO_MAXIMO_FFT = 2048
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
        img = img.copy()
        img.thumbnail((LADO_MAXIMO, LADO_MAXIMO), Image.Resampling.LANCZOS)
    if min(img.size) < IMG_SIZE:
        f = IMG_SIZE / min(img.size)
        img = img.resize((max(IMG_SIZE, round(img.width * f)), max(IMG_SIZE, round(img.height * f))), Image.Resampling.LANCZOS)
    return img


def base_nativa_fft(img):
    """Conserva hasta 2048 px sin recomprimir para no borrar el ruido natural PRNU/Bayer de cámaras reales."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > LADO_MAXIMO_FFT:
        img = img.copy()
        img.thumbnail((LADO_MAXIMO_FFT, LADO_MAXIMO_FFT), Image.Resampling.LANCZOS)
    if min(img.size) < IMG_SIZE:
        f = IMG_SIZE / min(img.size)
        img = img.resize((max(IMG_SIZE, round(img.width * f)), max(IMG_SIZE, round(img.height * f))), Image.Resampling.LANCZOS)
    return img


def aumentar_par(img_rgb, img_fft, cfg):
    if random.random() < 0.5:
        img_rgb = img_rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        img_fft = img_fft.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.45:
        for mejora in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            factor = random.uniform(0.72, 1.28)
            img_rgb = mejora(img_rgb).enhance(factor)
            img_fft = mejora(img_fft).enhance(factor)
    if random.random() < cfg.prob_reescalado:
        f = random.uniform(max(0.5, IMG_SIZE / min(img_rgb.size)), 1.0)
        interp = random.choice(REMUESTREOS)
        img_rgb = img_rgb.resize((max(IMG_SIZE, round(img_rgb.width * f)), max(IMG_SIZE, round(img_rgb.height * f))), interp)
        img_fft = img_fft.resize((max(IMG_SIZE, round(img_fft.width * f)), max(IMG_SIZE, round(img_fft.height * f))), interp)
    if random.random() < cfg.prob_desenfoque:
        radio = random.uniform(0.1, 0.9)
        img_rgb = img_rgb.filter(ImageFilter.GaussianBlur(radius=radio))
        img_fft = img_fft.filter(ImageFilter.GaussianBlur(radius=radio))
    if random.random() < cfg.prob_jpeg:
        calidad = random.randint(cfg.jpeg_calidad_min, cfg.jpeg_calidad_max)
        img_rgb = comprimir_jpeg(img_rgb, calidad)
        img_fft = comprimir_jpeg(img_fft, calidad)
    else:
        img_rgb = comprimir_jpeg(img_rgb, CALIDAD_BASE)
    return img_rgb, img_fft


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
    img_rgb, img_fft = aumentar_par(base(img), base_nativa_fft(img), cfg)
    rgb = tensor_rgb(cuadrado(img_rgb, pos=random.random(), escala=random.uniform(0.75, 1.0)))
    return rgb, tensor_fft(img_fft, random.random(), random.random())


def par_evaluacion(img):
    img_fft = base_nativa_fft(img)
    img_rgb = comprimir_jpeg(base(img), CALIDAD_BASE)
    return tensor_rgb(cuadrado(img_rgb)), tensor_fft(img_fft)


def vistas_inferencia(img):
    """5 vistas deterministas conservando grano nativo en la rama FFT."""
    img_fft = base_nativa_fft(img)
    img_rgb = comprimir_jpeg(base(img), CALIDAD_BASE)
    plan = [((0.5, 1.0), (0.5, 0.5)), ((0.0, 1.0), (0.25, 0.25)), ((1.0, 1.0), (0.75, 0.25)),
            ((0.5, 0.85), (0.25, 0.75)), ((0.5, 0.75), (0.75, 0.75))]
    rgb = np.stack([tensor_rgb(cuadrado(img_rgb, p, e)) for (p, e), _ in plan])
    fft = np.stack([tensor_fft(img_fft, fx, fy) for _, (fx, fy) in plan])
    return rgb, fft

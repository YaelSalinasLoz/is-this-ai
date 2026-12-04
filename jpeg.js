// Se ejecuta en el trabajador. Las fotografías solo entran y salen de la memoria de WebAssembly.
async function cargarJpeg(url) {
  const respuesta = await fetch(url);
  if (!respuesta.ok) throw new Error("Could not read runtime/jpeg.wasm.");
  const modulo = await WebAssembly.compile(await respuesta.arrayBuffer());
  const sinArchivo = () => 8; // WASI EBADF. El códec usa buffers y no abre archivos.
  const { exports: jpg } = await WebAssembly.instantiate(modulo, { wasi_snapshot_preview1: {
    environ_sizes_get(count, size) {
      const mem = new DataView(jpg.memory.buffer);
      mem.setUint32(count, 0, true);
      mem.setUint32(size, 0, true);
      return 0;
    },
    environ_get: () => 0,
    fd_close: sinArchivo, fd_seek: sinArchivo, fd_write: sinArchivo, fd_read: sinArchivo,
    proc_exit: () => { throw new Error("The image decoder could not read this photo."); }
  } });
  jpg._initialize?.();

  function convertir(bytes, ancho, alto, canales, proceso) {
    const n = ancho * alto * canales;
    const origen = jpg.malloc(bytes.length);
    const salida = jpg.malloc(n);
    try {
      if (!origen || !salida) throw new Error("There is not enough memory for this photo.");
      new Uint8Array(jpg.memory.buffer, origen, bytes.length).set(bytes);
      if (!proceso(origen, salida)) throw new Error("The JPEG dimensions do not match.");
      return new Uint8Array(jpg.memory.buffer, salida, n).slice();
    } finally {
      jpg.free(origen);
      jpg.free(salida);
    }
  }
  return {
    decodificar(bytes, ancho, alto, canales) {
      return convertir(bytes, ancho, alto, canales, (a, b) =>
        jpg.decodificar(a, bytes.length, b, ancho, alto, canales));
    },
    recomprimir(bytes, ancho, alto, calidad) {
      return convertir(bytes, ancho, alto, 3, (a, b) =>
        jpg.recomprimir(a, ancho, alto, b, calidad));
    }
  };
}

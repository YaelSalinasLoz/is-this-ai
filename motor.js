const local = path => new URL(path, self.location.href).href;

async function cargarBibliotecas() {
  for (const ruta of ["jpeg.js", "runtime/python/pyodide.js", "runtime/ort/ort.wasm.min.js"]) {
    try {
      await new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.onload = resolve;
        script.onerror = () => reject(new Error("The browser could not load this file."));
        script.src = local(ruta);
        document.head.append(script);
      });
    } catch (error) {
      throw new Error(ruta + " · " + error.message);
    }
  }
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = local("runtime/ort/");
}

async function cargarPreparacion() {
  const py = await loadPyodide({ indexURL: local("runtime/python/") });
  py.registerJsModule("jpeg_pamela", await cargarJpeg(local("runtime/jpeg.wasm")));
  await py.loadPackage(["numpy", "pillow"]);
  const files = ["preprocesamiento.py", "preprocesamiento_b.py", "ensamble.py", "config_principal.json", "foto.py"];
  await Promise.all(files.map(async name => {
    const response = await fetch(local("detector/" + name));
    if (!response.ok) throw new Error("Missing file: " + name);
    py.FS.writeFile(name, new Uint8Array(await response.arrayBuffer()));
  }));
  py.runPython("from foto import abrir_foto, preparar, combinar_vistas, resultado");
  return py;
}

async function loadWeights(model, progress) {
  // GitHub serves each part from the same origin. Rebuild the original ONNX bytes.
  const bytes = new Uint8Array(model.size);
  let offset = 0;
  for (const part of model.parts) {
    const response = await fetch(local("modelos/" + part));
    if (!response.ok) throw new Error("Could not download " + part);
    const reader = response.body.getReader();
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      bytes.set(value, offset);
      offset += value.byteLength;
      progress(offset / model.size);
    }
  }
  if (offset !== model.size) throw new Error("Incomplete model download. Please retry.");
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
  if (hex !== model.sha256) throw new Error("The model file failed its integrity check. Please retry.");
  return bytes;
}

async function puntuar(py, nombre, model, progress) {
  const bytes = await loadWeights(model, progress);
  const session = await ort.InferenceSession.create(bytes,
    { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  try {
    const vistas = py.runPython('preparar("' + nombre + '")');
    let entradas;
    try {
      entradas = vistas.toJs();
    } finally {
      vistas.destroy();
    }
    const [rgb, fft] = entradas;
    const datos = {
      rgb: new ort.Tensor("float32", rgb, [5, 3, 224, 224]),
      fft: new ort.Tensor("float32", fft, [5, 1, 224, 224])
    };
    const { prob_por_cuadro } = await session.run(datos, ["prob_por_cuadro"]);
    py.globals.set("por_vista", Array.from(prob_por_cuadro.data));
    return py.runPython("combinar_vistas(por_vista)");
  } finally {
    await session.release();
  }
}

async function detectar(foto, avance) {
  let etapa = "engine startup";
  try {
    await cargarBibliotecas();
    etapa = "image preparation";
    avance(1, "Preparing the detector");
    const py = await cargarPreparacion();
    etapa = "image decoding";
    py.FS.writeFile("entrada", new Uint8Array(await foto.arrayBuffer()));
    const mensaje = py.runPython("abrir_foto()");
    py.FS.unlink("entrada");
    if (mensaje) return { error: mensaje };
    const index = await fetch(local("modelos/index.json"));
    if (!index.ok) throw new Error("Could not load the model index.");
    const models = await index.json();
    etapa = "model A";
    avance(2, "Running the first model");
    const a = await puntuar(py, "a", models.a, ratio => avance(2, ratio < 1 ? "Loading the first model" : "Running the first model", ratio));
    etapa = "model B";
    avance(3, "Running the second model");
    const b = await puntuar(py, "b", models.b, ratio => avance(3, ratio < 1 ? "Loading the second model" : "Running the second model", ratio));
    py.globals.set("pa", a);
    py.globals.set("pb", b);
    return { resultado: JSON.parse(py.runPython("resultado(pa, pb)")) };
  } catch (error) {
    console.error("Is this AI?", etapa, error);
    const detalle = String(error?.message || error).trim().split("\n").pop().slice(0, 400);
    return { error: "Analysis failed during " + etapa + ". " + detalle };
  }
}

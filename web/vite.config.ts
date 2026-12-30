import { defineConfig } from "vite";

export default defineConfig({
  base: "./", // works under any path, including GitHub Pages
  build: { rolldownOptions: { input: ["index", "cooperation", "competition", "groups", "check"].map((name) => `${name}.html`) } },
  worker: { format: "es" },
  optimizeDeps: { exclude: ["pyodide"] },
  server: { fs: { allow: [".."] } }, // the Python engine lives outside web/
});

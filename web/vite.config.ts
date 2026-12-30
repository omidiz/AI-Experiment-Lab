import { defineConfig } from "vite";

export default defineConfig({
  base: "./", // works under any path, including GitHub Pages
  worker: { format: "es" },
  optimizeDeps: { exclude: ["pyodide"] },
  server: { fs: { allow: [".."] } }, // the Python engine lives outside web/
});

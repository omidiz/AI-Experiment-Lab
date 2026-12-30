import { defineConfig } from "vite";

export default defineConfig({
  base: "./", // works under any path, including GitHub Pages
  build: { rolldownOptions: { input: ["index.html", "cooperation.html", "check.html"] } },
  worker: { format: "es" },
  optimizeDeps: { exclude: ["pyodide"] },
  server: { fs: { allow: [".."] } }, // the Python engine lives outside web/
});

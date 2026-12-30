import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";
import solid from "vite-plugin-solid";

const here = path.dirname(fileURLToPath(import.meta.url));

/** The licences of what goes out to a friend's browser with the page. */
function licences(): Plugin {
  return {
    name: "cinema-licences",
    generateBundle() {
      const said = [
        ["hls.js", "node_modules/hls.js/LICENSE"],
        ["Solid", "node_modules/solid-js/LICENSE"],
        ["Bricolage Grotesque", "LICENSES/BricolageGrotesque-OFL.txt"],
        ["Space Grotesk", "LICENSES/SpaceGrotesk-OFL.txt"],
        ["Space Mono", "LICENSES/SpaceMono-OFL.txt"],
      ].map(([name, file]) => `${name}\n${"=".repeat(name.length)}\n\n${fs.readFileSync(path.join(here, file), "utf8").trim()}\n`);
      this.emitFile({ type: "asset", fileName: "licences.txt", source: said.join("\n\n") });
    },
  };
}

// The page a friend watches on (src/cinema), built into files the cinema
// serves by their names (cinema/page.py, `site`). Its HTML is the cinema's.
export default defineConfig({
  base: "./",
  publicDir: "src/cinema/public",
  plugins: [solid(), licences()],
  build: {
    outDir: "../cinema/site",
    emptyOutDir: true,
    // Friends' browsers, and not the desk app's own.
    target: ["chrome111", "edge111", "firefox114", "safari16.4"],
    modulePreload: false,
    assetsInlineLimit: 0,
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      input: { watch: path.join(here, "src/cinema/watch.tsx") },
      output: {
        entryFileNames: "[name].js",
        assetFileNames: ({ names }) => (names[0]?.endsWith(".css") ? "look.css" : "[name][extname]"),
      },
    },
  },
});

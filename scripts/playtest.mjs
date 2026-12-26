// Builds the game as plain files that open anywhere, to try a net without touching the published site.
//   node scripts/playtest.mjs OUT_DIR [game id, default deep]
import { build } from "esbuild";
import { compile } from "@tailwindcss/node";
import { Scanner } from "@tailwindcss/oxide";
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

const root = path.resolve(import.meta.dirname, "..");
const [out, game = "deep"] = process.argv.slice(2);
if (!out) throw new Error("node scripts/playtest.mjs OUT_DIR [game id]");
mkdirSync(path.join(out, "model"), { recursive: true });

await build({
  stdin: {
    contents: `import { createRoot } from "react-dom/client"; import { Game } from "@/components/yaniv/game";
createRoot(document.getElementById("root")!).render(<Game />);`,
    loader: "tsx",
    resolveDir: root,
  },
  bundle: true,
  minify: true,
  format: "iife",
  jsx: "automatic",
  alias: { "@": path.join(root, "src") },
  define: {
    "process.env.NODE_ENV": '"production"',
    "process.env.NEXT_PUBLIC_BASE_PATH": '"."',
    "process.env.NEXT_PUBLIC_GAME": JSON.stringify(game),
  },
  outfile: path.join(out, "game.js"),
});

const css = await compile(readFileSync(path.join(root, "src/app/globals.css"), "utf8"), {
  base: path.join(root, "src/app"),
  onDependency() {},
});
const found = new Scanner({ sources: [{ base: path.join(root, "src"), pattern: "**/*", negated: false }] }).scan();
writeFileSync(path.join(out, "game.css"), css.build(found));
copyFileSync(path.join(root, `public/model/yaniv-net-${game}.json`), path.join(out, `model/yaniv-net-${game}.json`));
writeFileSync(
  path.join(out, "index.html"),
  `<!DOCTYPE html>
<html lang="en" class="h-full antialiased" style="--font-outfit:'Outfit',sans-serif;--font-display:'Fraunces',serif">
<head>
<meta charset="utf-8">
<title>Yaniv against the self-play net</title>
<meta name="claude:search" content="A two-player card game of Yaniv against a neural network that taught itself. The player throws a card or a set, draws from the deck or the open pile, and calls Yaniv at 7 points or less; the lower score wins the match at 100. A dark card table with gold accents.">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#120e0b">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,100..900&family=Outfit:wght@100..900&display=swap">
<link rel="stylesheet" href="game.css">
</head>
<body class="min-h-full bg-[#120e0b] text-[#f6edd9]">
<div id="root"></div>
<script src="game.js"></script>
</body>
</html>
`,
);
console.log(`written to ${out}`);

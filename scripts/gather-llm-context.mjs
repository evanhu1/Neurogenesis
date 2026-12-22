import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = fileURLToPath(new URL("../", import.meta.url));
const targets = [
  ["brain", "brain crate"],
  ["world-sim", "world simulation crate"],
  ["types", "shared domain types"],
  ["config", "ecology configuration"],
];

function collectModules(crate, check) {
  const root = `${crate}/src`;
  const source = `${root}/lib.rs`;
  const files = new Set(
    readdirSync(path.join(repoRoot, root), { recursive: true })
      .filter((name) => name.endsWith(".rs"))
      .map((name) => `${root}/${name.replaceAll(path.sep, "/")}`),
  );
  const sections = new Map();

  function visit(file, directory) {
    if (sections.has(file)) return;
    const content = readFileSync(path.join(repoRoot, file), "utf8");
    sections.set(file, content);

    const declaration = /^\s*(?:pub(?:\([^)]+\))?\s+)?mod\s+(?:r#)?([A-Za-z_]\w*)\s*;/gm;
    for (const [, name] of content.matchAll(declaration)) {
      const child = `${directory}/${name}`;
      const candidates = [`${child}.rs`, `${child}/mod.rs`].filter((p) => files.has(p));
      if (candidates.length !== 1) {
        const reason = candidates.length ? "Ambiguous" : "Missing";
        throw new Error(`${reason} module '${name}' in ${file}. Expected ${child}.rs or ${child}/mod.rs`);
      }
      visit(candidates[0], child);
    }
  }

  visit(source, root);
  if (check) {
    for (const file of files) {
      if (file === `${root}/main.rs` || file.startsWith(`${root}/bin/`)) continue;
      if (!sections.has(file)) throw new Error(`${file} is missing from the ${crate} context`);
    }
  }
  return { source, sections };
}

function renderBundle({ title, source, sections }) {
  const lines = [
    `# ${title} stitched context`,
    `# Source root: ${source}`,
    `# Included files: ${sections.size}`,
  ];
  for (const [file, content] of sections) {
    lines.push(
      `// ===== BEGIN FILE: ${file} =====`,
      content.trimEnd(),
      `// ===== END FILE: ${file} =====`,
    );
  }
  return lines.join("\n") + "\n";
}

function main(output) {
  const check = output === "--check";
  const bundles = targets.map(([crate, title]) => ({
    name: crate.replaceAll("-", "_") + "_context.rs",
    title,
    ...collectModules(crate, check),
  }));
  if (check) {
    const count = bundles.reduce((n, bundle) => n + bundle.sections.size, 0);
    console.log(`Checked ${count} Rust sources in ${bundles.length} context bundles`);
    return;
  }

  const directory = path.resolve(repoRoot, output ?? "artifacts/llm-context");
  mkdirSync(directory, { recursive: true });
  for (const bundle of bundles) {
    writeFileSync(path.join(directory, bundle.name), renderBundle(bundle));
  }
  const relative = path.relative(repoRoot, directory);
  console.log(`${bundles.length} stitched context files written to ${relative}`);
  for (const { name } of bundles) console.log(`- ${path.join(relative, name)}`);
}

try {
  main(process.argv[2]);
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}

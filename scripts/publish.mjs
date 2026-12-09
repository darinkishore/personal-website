#!/usr/bin/env node
/**
 * Publish a Markdown note (e.g. from ~/vault/05_Thinking/Essays/drafts/) into
 * src/content/blog/ with valid AstroPaper frontmatter and copied Obsidian images.
 *
 * Usage:
 *   pnpm run publish:post <path-to-md> --slug <slug> [--title "..."] [--description "..."]
 *                         [--tags a,b,c] [--draft] [--skip-build] [--push]
 */
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { execFileSync } from "node:child_process";

const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const BLOG_DIR = path.join(REPO_ROOT, "src/content/blog");
const PUBLIC_BLOG_IMG_DIR = path.join(REPO_ROOT, "public/assets/blog");
const DEFAULT_IMAGE_DIRS = [
  path.join(os.homedir(), "vault/90_Resources/images"),
  path.join(os.homedir(), "vault/99_Archive/91-random-images"),
];

function parseArgs(argv) {
  const opts = {
    source: null,
    slug: null,
    title: null,
    description: null,
    tags: null,
    draft: false,
    skipBuild: false,
    push: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--slug") opts.slug = argv[++i];
    else if (arg === "--title") opts.title = argv[++i];
    else if (arg === "--description" || arg === "--desc") opts.description = argv[++i];
    else if (arg === "--tags") opts.tags = argv[++i];
    else if (arg === "--draft") opts.draft = true;
    else if (arg === "--skip-build") opts.skipBuild = true;
    else if (arg === "--push") opts.push = true;
    else if (arg === "-h" || arg === "--help") {
      console.log(
        "Usage: pnpm run publish:post <file.md> [--slug slug] [--title title] [--description desc] [--tags a,b] [--draft] [--skip-build] [--push]"
      );
      process.exit(0);
    } else if (!arg.startsWith("-") && !opts.source) {
      opts.source = arg;
    } else {
      console.error(`Unknown argument: ${arg}`);
      process.exit(1);
    }
  }
  if (!opts.source) {
    console.error("Missing input Markdown file path.");
    process.exit(1);
  }
  return opts;
}

function slugify(str) {
  return str
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function splitFrontmatter(raw) {
  const m = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/);
  if (!m) return { fm: {}, body: raw };
  const fm = {};
  let currentKey = null;
  for (const line of m[1].split(/\r?\n/)) {
    const listItem = line.match(/^\s*-\s+(.+)$/);
    if (listItem && currentKey) {
      if (!Array.isArray(fm[currentKey])) fm[currentKey] = [];
      fm[currentKey].push(listItem[1].trim().replace(/^["']|["']$/g, ""));
      continue;
    }
    const kv = line.match(/^([A-Za-z0-9_-]+):\s*(.*)$/);
    if (!kv) continue;
    currentKey = kv[1];
    const val = kv[2].trim();
    if (val === "") {
      fm[currentKey] = [];
    } else {
      fm[currentKey] = val.replace(/^["']|["']$/g, "");
    }
  }
  return { fm, body: m[2] };
}

function findImage(filename, sourceDir) {
  const candidates = [
    path.resolve(sourceDir, filename),
    ...DEFAULT_IMAGE_DIRS.map(d => path.join(d, filename)),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c) && fs.statSync(c).isFile()) return c;
  }
  return null;
}

function yamlEscape(str) {
  return JSON.stringify(String(str));
}

const opts = parseArgs(process.argv.slice(2));
const sourcePath = path.resolve(opts.source.replace(/^~(?=\/|$)/, os.homedir()));
if (!fs.existsSync(sourcePath)) {
  console.error(`Source file not found: ${sourcePath}`);
  process.exit(1);
}

const raw = fs.readFileSync(sourcePath, "utf8");
const { fm, body: rawBody } = splitFrontmatter(raw);
const sourceDir = path.dirname(sourcePath);

// Infer title from --title, frontmatter, first H1, or filename
let body = rawBody;
let inferredTitle = opts.title || (typeof fm.title === "string" && fm.title) || null;
if (!inferredTitle) {
  const h1 = body.match(/^\s*#\s+(.+)\r?\n+/);
  if (h1) {
    inferredTitle = h1[1].trim();
    body = body.slice(h1[0].length);
  } else {
    inferredTitle = path.basename(sourcePath, path.extname(sourcePath));
  }
}

const slug = slugify(opts.slug || (typeof fm.slug === "string" && fm.slug) || inferredTitle);
const description =
  opts.description ||
  (typeof fm.description === "string" && fm.description) ||
  body
    .split(/\r?\n\r?\n/)
    .map(p => p.replace(/[#>*_`[\]()]/g, "").trim())
    .find(p => p.length > 20)
    ?.slice(0, 155) ||
  inferredTitle;

const rawTags = opts.tags
  ? opts.tags.split(",").map(s => s.trim()).filter(Boolean)
  : Array.isArray(fm.tags)
    ? fm.tags
    : typeof fm.tags === "string"
      ? fm.tags.split(/[\s,]+/).filter(Boolean)
      : ["ai"];
const tags = rawTags.length > 0 ? rawTags : ["ai"];
const pubDatetime =
  typeof fm.pubDatetime === "string" && fm.pubDatetime
    ? fm.pubDatetime
    : new Date().toISOString();

// Convert Obsidian image embeds ![[file.png]] or ![[file.png|alt]] and copy images
const copiedImages = [];
const missingImages = [];
body = body.replace(/!\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g, (_m, target, alt) => {
  const filename = path.basename(target.trim());
  const altText = (alt || path.basename(filename, path.extname(filename))).trim();
  const found = findImage(filename, sourceDir);
  const safeName = filename.replace(/\s+/g, "-");
  if (found) {
    fs.mkdirSync(PUBLIC_BLOG_IMG_DIR, { recursive: true });
    const dest = path.join(PUBLIC_BLOG_IMG_DIR, safeName);
    fs.copyFileSync(found, dest);
    copiedImages.push(safeName);
  } else {
    missingImages.push(filename);
  }
  return `![${altText}](/assets/blog/${encodeURIComponent(safeName)})`;
});

// Warn on remaining Obsidian [[wikilinks]]
const wikilinks = [...body.matchAll(/(?<!!)\[\[([^\]]+)\]\]/g)].map(m => m[1]);
if (wikilinks.length > 0) {
  console.warn(`Warning: ${wikilinks.length} Obsidian wikilink(s) remain in body: ${wikilinks.join(", ")}`);
}
if (missingImages.length > 0) {
  console.warn(`Warning: Could not find embedded image(s): ${missingImages.join(", ")}`);
}

const frontmatter = [
  "---",
  `author: ${yamlEscape(typeof fm.author === "string" && fm.author ? fm.author : "Darin Kishore")}`,
  `pubDatetime: ${pubDatetime}`,
  `title: ${yamlEscape(inferredTitle)}`,
  `slug: ${slug}`,
  `featured: false`,
  `draft: ${opts.draft ? "true" : "false"}`,
  "tags:",
  ...tags.map(t => `  - ${t}`),
  `description: ${yamlEscape(description)}`,
  "---",
  "",
].join("\n");

const outFile = path.join(BLOG_DIR, `${slug}.md`);
fs.writeFileSync(outFile, `${frontmatter}\n${body.trimStart().replace(/\s*$/, "\n")}`, "utf8");
console.log(`Wrote ${path.relative(REPO_ROOT, outFile)} (draft=${opts.draft})`);
if (copiedImages.length > 0) {
  console.log(`Copied images: ${copiedImages.join(", ")}`);
}

if (!opts.skipBuild) {
  console.log("Running pnpm run build to verify Astro + Zod schema...");
  execFileSync("pnpm", ["run", "build"], { cwd: REPO_ROOT, stdio: "inherit" });
}

if (opts.push) {
  const pathsToAdd = [
    path.relative(REPO_ROOT, outFile),
    ...copiedImages.map(img => path.join("public/assets/blog", img)),
  ];
  execFileSync("git", ["add", "--", ...pathsToAdd], { cwd: REPO_ROOT, stdio: "inherit" });
  execFileSync("git", ["commit", "-m", `feat(blog): publish ${slug}`], {
    cwd: REPO_ROOT,
    stdio: "inherit",
  });
  execFileSync("git", ["push", "origin", "main"], { cwd: REPO_ROOT, stdio: "inherit" });
  console.log(`Pushed! Vercel will deploy https://www.darinkishore.com/posts/${slug}/`);
} else {
  console.log("Local verification complete. Re-run with --push (or git push) to deploy live.");
}

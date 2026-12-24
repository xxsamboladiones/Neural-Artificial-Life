import { readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";

const testsDirectory = fileURLToPath(new URL("../tests/", import.meta.url));
const testFiles = readdirSync(testsDirectory)
  .filter((name) => name.endsWith(".test.ts"))
  .sort()
  .map((name) => join(testsDirectory, name));

if (testFiles.length === 0) {
  throw new Error("Nenhum arquivo *.test.ts encontrado em tests/.");
}

const result = spawnSync(
  process.execPath,
  ["--import", "tsx", "--test", ...testFiles],
  { stdio: "inherit", windowsHide: true }
);

if (result.error) throw result.error;
process.exit(result.status ?? 1);

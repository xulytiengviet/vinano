const fs = require("node:fs");
const c = require("./cvnss.cjs");
const words = JSON.parse(fs.readFileSync(0, "utf8"));
if (!c.selfTest().ok) throw new Error("CVNSS self-test failed");
process.stdout.write(JSON.stringify(words.map(w => c.fromCqn(w).cvss)));

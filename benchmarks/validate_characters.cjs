// Test only. Install gltf-validator 2.0.0-dev.3.10 separately.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const validator = require('gltf-validator');

async function inspect(file) {
  const result = await validator.validateBytes(new Uint8Array(fs.readFileSync(file)), {maxIssues: 500});
  const issues = result.issues;
  assert(!issues.truncated);
  const codes = issues.messages.filter(x => x.severity < 2)
    .map(x => [x.code, x.severity, x.pointer, x.message]);
  return {errors: issues.numErrors, warnings: issues.numWarnings, codes};
}

async function main(inputs, dir) {
  const {characters, runs} = JSON.parse(fs.readFileSync(path.join(dir, 'results.json')));
  const assets = {};
  for (const id of Object.keys(characters)) {
    const source = await inspect(path.join(inputs, id + '.glb'));
    let checked = 0;
    for (const row of runs.filter(x => x.asset === id)) {
      const file = row.motion + (row.lock ? '.locked' : '') + '.glb';
      const target = await inspect(path.join(dir, id, row.model, file));
      assert.deepEqual(target, source, [id, row.model, file].join('/'));
      checked++;
    }
    assets[id] = {...source, checked};
  }
  fs.writeFileSync(path.join(dir, 'validator.json'), JSON.stringify(assets, null, 2) + '\n');
}

main(...process.argv.slice(2)).catch(error => { console.error(error); process.exitCode = 1; });

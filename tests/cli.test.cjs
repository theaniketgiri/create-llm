const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const cli = path.resolve(__dirname, '../dist/index.js');
const pkg = require('../package.json');
function run(cwd, args) {
  return spawnSync(process.execPath, [cli, ...args], { cwd, encoding: 'utf8', timeout: 20000, stdio: ['ignore', 'pipe', 'pipe'] });
}
function sandbox(t) {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'create-llm-'));
  t.after(() => fs.rmSync(cwd, { recursive: true, force: true }));
  return cwd;
}
function ok(result) {
  assert.ifError(result.error);
  assert.equal(result.status, 0, result.stdout + result.stderr);
}
test('version matches package metadata', t => {
  const result = run(sandbox(t), ['--version']);
  ok(result);
  assert.equal(result.stdout.trim(), pkg.version);
});
test('yes creates default project without stdin', t => {
  const cwd = sandbox(t);
  ok(run(cwd, ['--yes']));
  const config = require(path.join(cwd, 'my-llm', 'llm.config.js'));
  assert.equal(config.model.dim, 128);
  assert.ok(fs.existsSync(path.join(cwd, 'my-llm', 'training/train.py')));
});
test('all templates scaffold with explicit tokenizer and no stdin', t => {
  const cwd = sandbox(t);
  for (const name of ['nano','tiny','small','base','custom']) {
    const project = 'test-' + name;
    ok(run(cwd, [project, '--template', name, '--tokenizer', 'unigram', '--yes']));
    const root = path.join(cwd, project);
    const config = require(path.join(root, 'llm.config.js'));
    assert.equal(config.tokenizer.type, 'unigram');
    assert.ok(fs.readFileSync(path.join(root,'tokenizer/train.py'),'utf8').includes("default='unigram'"));
    assert.ok(fs.readFileSync(path.join(root,'data/prepare.py'),'utf8').includes('default=' + config.data.max_length + ','));
    for (const file of ['requirements.txt','README.md','training/train.py','data/prepare.py','chat.py']) {
      assert.ok(fs.existsSync(path.join(root,file)), file);
    }
  }
});
test('invalid arguments and existing directories fail without overwrite', t => {
  const cwd = sandbox(t);
  assert.equal(run(cwd, ['test-project','--template','unknown','--yes']).status, 1);
  assert.equal(run(cwd, ['test-project','--tokenizer','unknown','--yes']).status, 1);
  assert.equal(run(cwd, ['../outside','--yes']).status, 1);
  fs.mkdirSync(path.join(cwd, 'existing'));
  fs.writeFileSync(path.join(cwd, 'existing', 'sentinel'), 'preserve');
  assert.equal(run(cwd, ['existing','--yes']).status, 1);
  assert.equal(fs.readFileSync(path.join(cwd,'existing','sentinel'),'utf8'), 'preserve');
});

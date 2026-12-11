/* Execute the generated application with DOM/widget/network boundaries mocked.
   No copy of renderUnifiedState, options, or change listeners lives in this test. */
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const elements = new Map();
class Element {
  constructor() {
    this.value = ''; this.textContent = ''; this.title = ''; this.dataset = {};
    this.style = {}; this.children = []; this.listeners = new Map();
    this.classList = {add() {}, remove() {}, toggle() {}};
  }
  addEventListener(type, fn) { this.listeners.set(type, [...(this.listeners.get(type) || []), fn]); }
  dispatch(type) { for (const fn of this.listeners.get(type) || []) fn({target:this}); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute() {}
  removeAttribute() {}
  querySelector() { return new Element(); }
  get firstElementChild() { return this.children[0] ||= new Element(); }
  get lastElementChild() { return this.firstElementChild; }
  get selectedOptions() { return this.options.filter(option => option.value === this.value); }
}
const element = id => {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
};
const profile = element('profile');
profile.options = input.profiles.map(row => ({value:row.value, textContent:row.label}));
profile.value = input.defaultProfile;
element('render-dpi').value = '120'; element('rotation').value = '0';
element('unified-profile-note').textContent = input.initialNote;
assert(input.initialNote.includes('выбранный'), 'HTML should refer to the explicit selection');
const widget = () => ({refresh() {}, reset() {}, context() {}});
let responseJob, requests = 0;
const context = {
  document: {getElementById:element, querySelectorAll:() => [],
    createElement:() => new Element(), addEventListener() {}},
  createCadEditor:widget, createInspector:widget, createCorrections:widget,
  createTables:widget, createRuntimeStatus:widget, renderSearchCoverage() {},
  setInterval() {}, setTimeout() {}, clearTimeout() {},
  URL, URLSearchParams, Intl, location:{origin:'https://isolated.invalid', hash:''},
  history:{replaceState() {}},
  async fetch(url) {
    requests++;
    assert.equal(url.pathname, '/v1/jobs/fixture');
    return {ok:true, json:async () => responseJob};
  },
};
// Strip only external widget imports. Keep all generated application functions
// and event registrations; expose its existing closures instead of starting HTTP.
const bootstrap = '  bootstrap();\n})();';
assert.equal(input.javascript.split(bootstrap).length, 2);
const executable = input.javascript.replace(/^import .*;\r?\n/gm, '').replace(bootstrap,
  '  globalThis.testUI = {state, options, renderUnifiedState, refreshJob};\n})();');
vm.createContext(context);
vm.runInContext(executable, context, {filename:'actual-generated-app.js', timeout:5000});
const ui = context.testUI, note = element('unified-profile-note');
const cases = [];
function verifySelections(label, current = null, bindingLabel = '', sha = '') {
  ui.state.job = current ? {versions:[current]} : null;
  ui.state.version = current?.version || null;
  const saved = current && JSON.stringify(current), priorRequests = requests;
  for (const choice of input.profiles) {
    profile.value = choice.value;
    profile.dispatch('change'); // Test the actual registered change listener.
    assert(note.textContent.endsWith(`Новая обработка — ${choice.label}.`), label + ': selected label');
    assert.equal(ui.options().profile, choice.value, label + ': submitted profile');
    assert.equal(note.title, sha, label + ': historical binding hash');
    if (current) {
      assert(note.textContent.startsWith(`Открыта версия v${current.version}: ${bindingLabel}. `));
      assert.equal(JSON.stringify(current), saved, 'The saved run must remain unchanged');
    } else assert(!note.textContent.includes('Открыта версия'));
    assert.equal(requests, priorRequests, 'Selecting a hint must not start processing');
    cases.push(label + ':' + choice.value);
  }
}
function run(binding, status = 'completed') {
  return {version:7, status, options:{profile:'old_profile', render_dpi:120,
    image_dpi:null, rotation_deg:0, _profile_binding:binding}};
}
(async () => {
  verifySelections('no-run');
  verifySelections('old-run', run({label:'Сохранённый профиль', name:'old_profile', sha256:'old-sha'}),
    'Сохранённый профиль', 'old-sha');
  verifySelections('current-run', run({label:input.profiles[2].label, name:input.profiles[2].value,
    sha256:'new-sha'}, 'running'), input.profiles[2].label, 'new-sha');
  const summaryRun = run(undefined); summaryRun.summary = {processing_profile:{label:'Из отчёта', sha256:'summary-sha'}};
  verifySelections('summary-binding', summaryRun, 'Из отчёта', 'summary-sha');
  verifySelections('binding-name', run({name:'saved_name'}), 'saved_name');
  verifySelections('raw-profile', run(undefined), 'old_profile');

  // Exercise the real version refresh: the existing next-run reset stays intact,
  // while the saved run's profile and label remain those of the selected version.
  const saved = run({label:'Сохранённый профиль', name:'old_profile', sha256:'old-sha'}, 'failed');
  responseJob = {original_name:'fixture.png', latest_version:7, versions:[saved]};
  const before = JSON.stringify(responseJob);
  ui.state.jobId = 'fixture'; ui.state.job = null; ui.state.version = 7;
  ui.state.optionsKey = ''; profile.value = input.profiles[2].value;
  await ui.refreshJob();
  assert.equal(requests, 1);
  assert.equal(profile.value, input.defaultProfile, 'Opening a version keeps the existing default reset');
  assert(note.textContent.startsWith('Открыта версия v7: Сохранённый профиль. '));
  assert(note.textContent.endsWith(`Новая обработка — ${input.profiles[0].label}.`));
  assert.equal(note.title, 'old-sha');
  assert.equal(JSON.stringify(responseJob), before);
  cases.push('actual-version-refresh-default-reset-preserved');
  process.stdout.write(JSON.stringify({status:'PASS', node:process.version, cases}));
})().catch(error => { console.error(error); process.exitCode = 1; });

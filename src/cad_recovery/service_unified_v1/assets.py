"""One executable profile over the retained V33 upload, viewer and editor UI."""
import re

from cad_recovery import cad_editor_api_v1 as editor
from cad_recovery.unified_service_profile_v1 import NAME, LABEL, COMPACT_NAME, COMPACT_LABEL, DEFENSE_NAME, DEFENSE_LABEL
from cad_recovery.web_response_scope_v1 import replace_once
from cad_recovery.frontend_asset_contract_v1 import validate_app_template


def html(source):
    selector = '<select id="profile">'
    pattern = re.escape(selector) + r'.*?</select>'
    source, count = re.subn(pattern, lambda _: selector +
        f'<option value="{NAME}" selected>{LABEL}</option>'
        f'<option value="{COMPACT_NAME}">{COMPACT_LABEL}</option>'
        f'<option value="{DEFENSE_NAME}">{DEFENSE_LABEL}</option></select>'
        '<p id="unified-profile-note" class="fine-print" role="status">'
        'Для новой обработки используется профиль, выбранный выше. '
        'Ранее сохранённые версии сохраняют свой результат и профиль.</p>', source, flags=re.S)
    if count != 1:
        raise ValueError('Unified profile selector changed')
    source = source.replace('PDF, PNG, JPEG · до 50 МБ', 'PNG, JPEG · до 50 МиБ; PDF · до 512 МиБ')
    source = replace_once(source,
        'Для новой сборки выберите «CAD · целые объекты и рамка». Результат можно просмотреть и скачать в DXF.',
        'Текущий объединённый профиль создаёт DXF. Проверьте объекты и слои, при необходимости откройте редактор.')
    source = replace_once(source, '<button id="reprocess-button"',
        '<button id="cancel-processing" type="button" class="text-button" hidden>Отменить обработку</button>'
        '<button id="reprocess-button"')
    steps = (
        '<li><strong>Загрузите чертёж</strong><p>PNG и JPEG — до 50 МиБ, PDF — до 512 МиБ. '
        'Большие листы, в том числе свыше 100 Мп, обрабатываются отдельно от навигационного предпросмотра. '
        'Оригинал сохраняется. Обработка выполняется в очереди; её можно отменить.</p></li>'
        '<li><strong>Проверьте объекты и слои</strong><p>Сравните DXF со сканом, проверьте линии, дуги, '
        'окружности, текст и размеры. Не все объекты подтверждаются автоматически. '
        'Физический масштаб требует отдельной проверки.</p></li>'
        '<li><strong>Исправьте и сохраните</strong><p>Кнопка «Редактировать чертёж» открывает редактор. '
        'Правки сохраняются отдельной ревизией; автоматический результат остаётся неизменным. '
        'Скачайте DXF или ZIP со шрифтами и проверьте файл в CAD.</p></li>'
    )
    source, count = re.subn(r'(<ol class="help-steps">).*?(</ol>)(?:<p class="help-note">.*?</p>)*',
        lambda match: match[1] + steps + match[2], source, flags=re.S)
    if count != 1:
        raise ValueError('Unified help layout changed')
    markup = editor.check_assets()['cad-editor.html']
    source = replace_once(source, '</head>',
        '<link rel="stylesheet" href="/demo/assets/cad-editor.css">'
        '<style>#correction-panel,#view-tables .table-workspace,#view-tables #text-review{display:none!important}</style></head>')
    source = replace_once(source, '<details id="correction-panel"',
        '<p class="fine-print">Для исправления геометрии, размеров и текста используйте '
        '«Редактировать чертёж». Повторная обработка отдельных таблиц в этом режиме недоступна.</p>'
        '<details id="correction-panel"')
    if '<div class="table-toolbar">' in source:
        source = replace_once(source, '<div class="table-toolbar">',
            '<p class="notice">Повторная обработка таблиц здесь недоступна. '
            'Текст и геометрию можно исправить кнопкой «Редактировать чертёж».</p><div class="table-toolbar">')
    return replace_once(source, '</body>', markup + '\n</body>')


def javascript(source):
    source = validate_app_template(source)
    from cad_recovery.cv_failure_diagnostics_v1 import upgrade_javascript
    source = upgrade_javascript(source)
    # Historical result options remain untouched. Only the next run selection is reset.
    source = replace_once(source, "$('profile').value = o.profile;", f"$('profile').value = '{NAME}';")
    source = replace_once(source, '  function chooseFile(file) {', '''  function unifiedLimit(file) {
    return /\\.pdf$/i.test(file?.name || '') ? 512 * 1024 * 1024 : 50 * 1024 * 1024;
  }
  function chooseFile(file) {''')
    source = replace_once(source,
        "if (file.size > 50 * 1024 * 1024 || !file.size) { toast('Файл должен быть непустым и не больше 50 МБ.', true); return; }",
        "if (file.size > unifiedLimit(file) || !file.size) { toast(`Файл должен быть непустым и не больше ${unifiedLimit(file)/1048576} МиБ.`, true); return; }")
    source = replace_once(source, 'xhr.timeout = 120000;',
        "xhr.timeout = /\\.pdf$/i.test(file.name) ? 600000 : 120000;")
    source = replace_once(source, '  function renderState() {', '''  function renderUnifiedState() {
    const r = run(), binding = r?.options?._profile_binding || r?.summary?.processing_profile;
    const note = $('unified-profile-note');
    const profile = $('profile'), label = profile.selectedOptions[0]?.textContent.trim() || profile.value;
    const next = `Новая обработка — ${label}.`;
    note.textContent = r ? `Открыта версия v${r.version}: ${binding?.label || binding?.name || r.options?.profile || 'исторический профиль'}. ${next}` : next;
    note.title = binding?.sha256 || '';
    const cancel = $('cancel-processing');
    cancel.hidden = !['queued', 'running'].includes(r?.status);
    cancel.disabled = cancel.dataset.pending === `${state.jobId}:${state.version}`;
  }
  async function cancelProcessing() {
    const r = run(); if (!r || !['queued', 'running'].includes(r.status)) return;
    const id = state.jobId, version = state.version, epoch = state.jobEpoch;
    const button = $('cancel-processing'); if (button.disabled) return;
    button.dataset.pending = `${id}:${version}`; renderUnifiedState();
    try {
      await request(`/v1/jobs/${encodeURIComponent(id)}/versions/${version}/cancel`, {method:'POST'});
      if (state.jobId === id && state.version === version && state.jobEpoch === epoch) await refreshJob();
    } catch (e) {
      if (state.jobId === id && state.version === version && state.jobEpoch === epoch) toast(e.message, true);
    } finally { delete button.dataset.pending; renderUnifiedState(); }
  }
  function renderState() {
    renderUnifiedState();''')
    source = replace_once(source, "  $('document-search').addEventListener",
        "  $('cancel-processing').addEventListener('click', cancelProcessing);\n"
        "  $('profile').addEventListener('change', renderUnifiedState);\n  $('document-search').addEventListener")
    source = replace_once(source, '  const errorLabels = {',
        "  const errorLabels = { user_cancelled: 'Обработка отменена. Исходник сохранён.',")
    source = replace_once(source, "result.lastElementChild.textContent = statusLabels[status] || 'Ожидаем ваш файл';",
        "result.lastElementChild.textContent = r?.error?.code === 'user_cancelled' ? 'Обработка отменена' : statusLabels[status] || 'Ожидаем ваш файл';")
    source = source.replace('{native_cad_layers_draft:', f"{{{NAME}: '{LABEL}', native_cad_layers_draft:")
    return editor.transform_javascript(source)


def editor_assets():
    sources = editor.check_assets()
    sources.pop('cad-editor.html')
    sources[editor.geometry.TEXT_FONT] = (editor.ASSETS / editor.geometry.TEXT_FONT).read_bytes()
    return sources

"""Opt-in selector and matching PDF limits over the unchanged V33 UI assets."""
from .web_c12_profile_v1 import NAME,LABEL
from .web_response_scope_v1 import replace_once


def html(source):
    marker='<option value="native_cad_layers_draft">'
    source=replace_once(source,marker,f'<option value="{NAME}">{LABEL}</option>'+marker)
    source=source.replace('PDF, PNG, JPEG · до 50 МБ','PNG, JPEG · до 50 МБ; PDF · до 512 МБ в новом экспериментальном режиме')
    hint='<p class="help-note">Новый режим «CAD · круги и размеры»: проверены PNG до 278,8 Мп и растровые PDF до 512 МиБ. Нативные размеры подтверждены на части PNG; PDF/JPEG сохраняют базовую обработку. Слои и физический масштаб требуют проверки.</p>'
    return replace_once(source,'<button class="button primary" data-close-dialog>К работе',hint+'<button class="button primary" data-close-dialog>К работе')


def javascript(source):
    source=replace_once(source,'  function chooseFile(file) {',f'''  function candidateLimit(file) {{
    return $('profile').value === '{NAME}' && /\\.pdf$/i.test(file?.name || '') ? 512 * 1024 * 1024 : 50 * 1024 * 1024;
  }}
  function candidateLimitMessage(file) {{ return `Файл должен быть непустым и не больше ${{candidateLimit(file) / 1048576}} МиБ для выбранного режима.`; }}
  function chooseFile(file) {{''')
    source=replace_once(source,"if (file.size > 50 * 1024 * 1024 || !file.size) { toast('Файл должен быть непустым и не больше 50 МБ.', true); return; }",
        'if (file.size > candidateLimit(file) || !file.size) { toast(candidateLimitMessage(file), true); return; }')
    source=replace_once(source,"$('submit-upload').disabled = !state.file || !state.online || state.uploading;",
        "$('submit-upload').disabled = !state.file || !state.online || state.uploading || state.file.size > candidateLimit(state.file);")
    source=replace_once(source,'const file = state.file; state.uploading = true;',
        'const file = state.file; if(file.size > candidateLimit(file)){ toast(candidateLimitMessage(file), true); return; } state.uploading = true;')
    source=replace_once(source,'xhr.timeout = 120000;',f"xhr.timeout = settings.profile === '{NAME}' && /\\.pdf$/i.test(file.name) ? 600000 : 120000;")
    marker="  $('document-search').addEventListener"
    source=replace_once(source,marker,"  $('profile').addEventListener('change', () => uploadControls());\n"+marker)
    source=source.replace('{native_cad_layers_draft:',f"{{{NAME}: '{LABEL}', native_cad_layers_draft:")
    return source

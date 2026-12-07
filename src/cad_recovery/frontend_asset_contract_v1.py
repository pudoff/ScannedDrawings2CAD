"""Validate inherited UI producer postconditions without optimization-dependent checks."""


class AssetTemplateError(ValueError):
    code = 'frontend_template_contract_changed'


APP_MARKERS = (
    ('runtime_status_declaration', 'const runtimeStatus=createRuntimeStatus({request});'),
    ('runtime_status_context', 'runtimeStatus.context({jobId:state.jobId,version:state.version,key:context(),status:run()?.status});'),
)


def validate_app_template(source):
    """Return the same text only after checking each inherited producer result."""
    if type(source) is not str:
        raise AssetTemplateError('Expected generated application JavaScript text')
    for name, marker in APP_MARKERS:
        if source.count(marker) != 1:
            raise AssetTemplateError('Application template postcondition changed: ' + name)
    return source

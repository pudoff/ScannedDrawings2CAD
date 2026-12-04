"""Per-upload PDF allowance using the existing cancellation-safe disk writer."""
from dataclasses import replace
from types import SimpleNamespace
from .service_profiles_v10.storage import Storage as Previous
from .upload_io_v1 import upload
from .web_c12_profile_v1 import PDF_LIMIT


def upload_limit(filename,legacy_limit):
    return PDF_LIMIT if filename.lower().endswith('.pdf') else legacy_limit


class Storage(Previous):
    async def upload_experimental(self,name,chunks):
        # Validate before selecting a limit; filename/path rules are unchanged.
        self.filename(name)
        local=SimpleNamespace(root=self.root,path=self.path,filename=self.filename,
            settings=replace(self.settings,max_upload_bytes=upload_limit(name,self.settings.max_upload_bytes)))
        return await upload(local,name,chunks)

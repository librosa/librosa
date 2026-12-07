from typing import Any

class Deprecated: ...

def rename_kw(
    *, old_name: str, old_value: Any, new_name: str, new_value: Any, version_deprecated: str, version_removed: str
) -> Any: ...
